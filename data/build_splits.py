#!/usr/bin/env python3
"""Data build step 2 (reference single-pass builder): repo-disjoint splits, chat rendering, and tokenization.

Input: <work-dir>/flash.jsonl.gz produced by data/convert.py.

Rules:
  - Partition by repo_key (sorted, then shuffled with Random(0)): dev-frac (0.03) for dev, and train for all remaining
    repositories.
  - Evaluation repositories are drawn only from repositories with at least one resolved trajectory (resolved == 1);
    dev keeps only resolved trajectories, at most one per (model, instance_id), and drops unresolved runs from those
    repositories so zero repositories overlap across splits.
  - Trajectories with malformed <think> blocks, raw DSML markers, or literal chat control tokens inside payloads are
    dropped before splitting.

Chat rendering layout:
  <|begin_of_text|>
  <|start_header_id|>system<|end_header_id|>\\n{system}<|eot_id|>
  <|start_header_id|>user<|end_header_id|>\\n{task}<|eot_id|>
  <|start_header_id|>assistant<|end_header_id|>\\n<think>\\n{thinking}\\n</think>\\n{reply}\\n<tool_call>\\n{"name": .., "arguments": {..}}\\n</tool_call><|eot_id|>
  <|start_header_id|>tool<|end_header_id|>\\n<tool_response>{output}</tool_response><|eot_id|>

Usage:
  python data/build_splits.py --work-dir ./work --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json --out ./swe_pretrain_data
"""
import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
import random

import numpy as np

BOS, EOS = 128000, 128001
META = ("id", "model", "dataset", "task_source", "instance_id", "repo", "repo_key", "language", "category", "license",
        "resolved", "finish_reason")
CONTROL = ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
           "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
DSML_MARKER = "\uff5cDSML\uff5c"


def render(r):
    out = ["<|begin_of_text|>"]
    if r.get("system"):
        out.append(f"<|start_header_id|>system<|end_header_id|>\n{r['system'].strip()}<|eot_id|>")
    for m in r["messages"]:
        if m["role"] == "assistant":
            body = []
            if m.get("thinking"):
                body.append(f"<think>\n{m['thinking'].strip()}\n</think>")
            if m.get("content"):
                body.append(m["content"].strip())
            for c in m.get("tool_calls") or []:
                try:
                    args = json.loads(c["arguments"])
                except Exception:
                    args = c["arguments"]
                body.append("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": args}, ensure_ascii=False) + "\n</tool_call>")
            out.append("<|start_header_id|>assistant<|end_header_id|>\n" + "\n".join(body) + "<|eot_id|>")
        elif m["role"] == "tool":
            out.append(f"<|start_header_id|>tool<|end_header_id|>\n<tool_response>{m['content'] or ''}</tool_response><|eot_id|>")
        else:
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n{(m['content'] or '').strip()}<|eot_id|>")
    return "".join(out)


def malformed(r):
    """Return a drop reason if any message payload contains leaked control/think/DSML tags, else None."""
    for m in r["messages"]:
        texts = [m.get("content") or "", m.get("thinking") or ""] + [c.get("arguments") or "" for c in m.get("tool_calls") or []]
        for t in texts:
            if DSML_MARKER in t:
                return "dsml"
            if any(c in t for c in CONTROL):
                return "control"
            if m["role"] == "assistant" and ("<think>" in t or "</think>" in t):
                return "think"
    return None


_TOK = None
_TOKENIZER_PATH = None


def _init_tok(tok_path):
    global _TOK, _TOKENIZER_PATH
    _TOKENIZER_PATH = str(tok_path)
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(_TOKENIZER_PATH)


def _encode(text):
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(_TOKENIZER_PATH)
    ids = _TOK.encode(text, add_special_tokens=False).ids
    if not ids or ids[0] != BOS:
        ids = [BOS] + ids
    return np.asarray(ids + [EOS], dtype=np.uint32)


def records(work_dir, limit=None):
    p = Path(work_dir) / "flash.jsonl.gz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing input file: {p}")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, help="Directory holding normalized flash.jsonl.gz from convert.py")
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    ap.add_argument("--out", required=True, help="Destination dataset directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dev-frac", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    keys = sorted({r["repo_key"] for r in records(a.work_dir, a.limit) if r["resolved"] == 1})
    random.Random(0).shuffle(keys)
    nd = round(len(keys) * a.dev_frac)
    split_of = {k: "dev" for k in keys[:nd]}

    out = Path(a.out)
    files, stats = {}, {}
    for sp in ("train", "dev"):
        (out / sp).mkdir(parents=True, exist_ok=True)
        files[sp] = (
            gzip.open(out / sp / "traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=1),
            gzip.open(out / sp / "sessions.jsonl.gz", "wt", encoding="utf-8", compresslevel=1),
            open(out / sp / "tokens.bin", "wb"),
        )
        stats[sp] = {"sessions": 0, "tokens": 0, "bytes": 0, "repos": set(), "by_model": {}, "resolved": 0, "dropped_failures": 0}
    offsets = {"train": [], "dev": []}
    pool = Pool(max(1, a.workers), initializer=_init_tok, initargs=(a.tokenizer,))
    batch = []

    def flush():
        texts = [render(r) for _, r in batch]
        toks = pool.map(_encode, texts, chunksize=8)
        for (sp, r), text, arr in zip(batch, texts, toks):
            tr, ss, tb = files[sp]
            r["split"] = sp
            tr.write(json.dumps(r, ensure_ascii=False) + "\n")
            ss.write(json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n")
            s = stats[sp]
            s["sessions"] += 1
            s["bytes"] += len(text.encode("utf-8"))
            s["repos"].add(r["repo_key"])
            s["resolved"] += int(r["resolved"] == 1)
            s["by_model"][r["model"]] = s["by_model"].get(r["model"], 0) + 1
            offsets[sp].append((s["tokens"], s["tokens"] + len(arr)))
            s["tokens"] += len(arr)
            tb.write(arr.tobytes())
        batch.clear()

    dropped = {}
    taken = set()
    for r in records(a.work_dir, a.limit):
        why = malformed(r)
        if why:
            dropped[f"{r['model']}:{why}"] = dropped.get(f"{r['model']}:{why}", 0) + 1
            continue
        sp = split_of.get(r["repo_key"], "train")
        if sp == "dev":
            if r["resolved"] != 1:
                stats[sp]["dropped_failures"] += 1
                continue
            if (r["model"], r["instance_id"]) in taken:
                stats[sp]["dropped_repeats"] = stats[sp].get("dropped_repeats", 0) + 1
                continue
            taken.add((r["model"], r["instance_id"]))
        batch.append((sp, r))
        if len(batch) >= 512:
            flush()
    flush()
    pool.close()
    pool.join()

    for sp, (tr, ss, tb) in files.items():
        tr.close()
        ss.close()
        tb.close()
        np.save(out / sp / "offsets.npy", np.asarray(offsets[sp], dtype=np.int64).reshape(-1, 2))
        s = stats[sp]
        s["repos"] = len(s["repos"])
        with open(out / sp / "stats.json", "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "split": sp,
                    **s,
                    "rule": f"repo_key Random(0) shuffle; dev {a.dev_frac} of eligible repos; dev successful only",
                },
                sf,
                indent=1,
            )
        print(sp, json.dumps(s))
    print("dropped malformed trajectories", dropped)
    with open(out / "dropped.json", "w", encoding="utf-8") as df:
        json.dump({"malformed_think_dropped": dropped}, df)


if __name__ == "__main__":
    main()
