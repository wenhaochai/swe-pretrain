#!/usr/bin/env python3
"""Fast parallel drop-in replacement for data/build_splits.py.

Produces byte-identical outputs after decompression (and byte-identical tokens.bin / offsets.npy)
in the exact same record order as build_splits.py:
  - Pass 1 scans flash.jsonl.gz using block-level zlib decompression
    and bounded regex extraction of (repo_key, resolved) with a safe JSON decoder fallback.
  - Pass 2 streams ordered chunks of raw JSONL lines through a bounded worker pool; workers perform
    JSON parsing, malformed() filtering, split assignment, chat rendering, tokenization, and
    per-chunk RFC 1952 gzip member compression (level 1).
  - The main process resolves the order-dependent eval deduplication rule
    ("one trajectory per (model, instance_id) in dev"), writes concatenated gzip members
    and token buffers in exact order, and computes cumulative int64 token offsets.

Usage:
  python data/build_splits_fast.py --work-dir ./work --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
      --out ./swe_pretrain_data --workers 16
"""
import argparse
from collections import deque
import json
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

BOS, EOS = 128000, 128001
META = ("id", "model", "dataset", "task_source", "instance_id", "repo", "repo_key", "language", "category", "license",
        "resolved", "finish_reason")
CONTROL = ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
           "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
DSML_MARKER = "\uff5cDSML\uff5c"
CHUNK_BYTES = 2 * 1024 * 1024
CHUNK_MAX_LINES = 64

# Anchored to byte 0 of the JSON object; matches only scalar metadata fields before "resolved"
_RE_RESOLVED = re.compile(
    rb'^\{\s*(?:"(?:id|model|dataset|task_source|instance_id|repo|language|category|license)"\s*:\s*'
    rb'(?:"(?:[^"\\]|\\.)*"|null|-?\d+)\s*,\s*)*"resolved"\s*:\s*(1|0|true|false|null)\s*,'
)
# Anchored to the end of the JSON object; matches unescaped repo_key string
_RE_REPO_KEY = re.compile(rb',\s*"repo_key"\s*:\s*"([^"\\]*)"\s*\}\s*$')

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

try:
    import msgspec as _msgspec

    class _Pass1Struct(_msgspec.Struct):
        repo_key: str
        resolved: int | bool | float | None = None

    _PASS1_DECODER = _msgspec.json.Decoder(_Pass1Struct)
except ImportError:
    _PASS1_DECODER = None


def iter_gz_lines(path, limit=None, block_size=4 * 1024 * 1024):
    """Yield raw UTF-8 JSONL lines (without trailing LF) from single- or multi-member gzip files."""
    if limit is not None and limit <= 0:
        return
    count = 0
    rem = b""
    decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
    with open(path, "rb") as f:
        buf = f.read(block_size)
        while buf:
            out = decomp.decompress(buf)
            if out:
                parts = (rem + out).split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    yield ln
                    count += 1
                    if limit is not None and count >= limit:
                        return
            if decomp.eof:
                unused = decomp.unused_data
                decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
                buf = unused if unused else f.read(block_size)
            else:
                buf = f.read(block_size)
        tail = decomp.flush()
        if tail:
            rem += tail
        if rem:
            yield rem


def _flash_path(work_dir):
    p = Path(work_dir) / "flash.jsonl.gz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing input file: {p}")
    return p


def _pass1_scan_file(path, limit=None):
    repos = set()
    for ln in iter_gz_lines(path, limit=limit):
        m1 = _RE_RESOLVED.match(ln, 0, 2048)
        if m1 is not None:
            val = m1.group(1)
            if val != b"1" and val != b"true":
                continue
            m2 = _RE_REPO_KEY.search(ln, max(0, len(ln) - 512))
            if m2 is not None:
                repos.add(m2.group(1).decode("utf-8"))
                continue
        if _orjson is not None:
            r = _orjson.loads(ln)
            if r["resolved"] == 1:
                repos.add(r["repo_key"])
        elif _PASS1_DECODER is not None:
            r = _PASS1_DECODER.decode(ln)
            if r.resolved == 1:
                repos.add(r.repo_key)
        else:
            r = json.loads(ln)
            if r["resolved"] == 1:
                repos.add(r["repo_key"])
    return repos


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


def _gzip1(data: bytes) -> bytes:
    if not data:
        return b""
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.compress(data) + c.flush()


def _empty_gzip1() -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.flush()


_TOK = None
_SPLIT_OF = None


def _init_worker(split_of, tok_path):
    global _TOK, _SPLIT_OF
    _SPLIT_OF = split_of
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(str(tok_path))


def _encode(text):
    ids = _TOK.encode(text, add_special_tokens=False).ids
    if not ids or ids[0] != BOS:
        ids = [BOS] + ids
    return np.asarray(ids + [EOS], dtype=np.uint32)


def _process_chunk(lines):
    dropped = {}
    dropped_failures = 0

    tr_sessions = 0
    tr_bytes = 0
    tr_repos = set()
    tr_resolved = 0
    tr_by_model = {}
    tr_trace_parts = []
    tr_sess_parts = []
    tr_tok_parts = []
    tr_tok_lens = []

    dev_candidates = []

    for raw in lines:
        r = json.loads(raw)
        why = malformed(r)
        if why:
            k = f"{r['model']}:{why}"
            dropped[k] = dropped.get(k, 0) + 1
            continue
        repo_key = r["repo_key"]
        sp = _SPLIT_OF.get(repo_key, "train")
        if sp == "dev":
            if r["resolved"] != 1:
                dropped_failures += 1
                continue
            text = render(r)
            text_nbytes = len(text.encode("utf-8"))
            r["split"] = "dev"
            trace_gz = _gzip1((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            sess_gz = _gzip1((json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
            arr = _encode(text)
            dev_candidates.append((r["model"], r["instance_id"], repo_key, text_nbytes, trace_gz, sess_gz, arr.tobytes(), int(len(arr))))
        else:
            text = render(r)
            tr_sessions += 1
            tr_bytes += len(text.encode("utf-8"))
            tr_repos.add(repo_key)
            tr_resolved += int(r["resolved"] == 1)
            model = r["model"]
            tr_by_model[model] = tr_by_model.get(model, 0) + 1
            r["split"] = "train"
            tr_trace_parts.append((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            tr_sess_parts.append((json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
            arr = _encode(text)
            tr_tok_parts.append(arr.tobytes())
            tr_tok_lens.append(int(len(arr)))

    tr_trace_gz = _gzip1(b"".join(tr_trace_parts)) if tr_trace_parts else b""
    tr_sess_gz = _gzip1(b"".join(tr_sess_parts)) if tr_sess_parts else b""
    tr_tok_bytes = b"".join(tr_tok_parts) if tr_tok_parts else b""

    return (
        dropped,
        dropped_failures,
        (tr_sessions, tr_bytes, tr_repos, tr_resolved, tr_by_model, tr_trace_gz, tr_sess_gz, tr_tok_bytes, tr_tok_lens),
        dev_candidates,
    )


def _iter_line_chunks(path, limit=None, chunk_bytes=CHUNK_BYTES, chunk_max_lines=CHUNK_MAX_LINES):
    buf = []
    nbytes = 0
    for ln in iter_gz_lines(path, limit=limit):
        buf.append(ln)
        nbytes += len(ln)
        if nbytes >= chunk_bytes or len(buf) >= chunk_max_lines:
            yield buf
            buf = []
            nbytes = 0
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, help="Directory holding normalized flash.jsonl.gz from convert.py")
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    ap.add_argument("--out", required=True, help="Destination dataset directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dev-frac", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    n_workers = max(1, a.workers)
    in_path = _flash_path(a.work_dir)
    keys = sorted(_pass1_scan_file(in_path, limit=a.limit))
    random.Random(0).shuffle(keys)
    nd = round(len(keys) * a.dev_frac)
    split_of = {k: "dev" for k in keys[:nd]}

    out = Path(a.out)
    files, stats = {}, {}
    for sp in ("train", "dev"):
        (out / sp).mkdir(parents=True, exist_ok=True)
        files[sp] = (
            open(out / sp / "traces.jsonl.gz", "wb"),
            open(out / sp / "sessions.jsonl.gz", "wb"),
            open(out / sp / "tokens.bin", "wb"),
        )
        stats[sp] = {"sessions": 0, "tokens": 0, "bytes": 0, "repos": set(), "by_model": {}, "resolved": 0, "dropped_failures": 0}

    tok_lens = {"train": [], "dev": []}
    dropped = {}
    taken = set()

    def consume(res):
        c_dropped, c_dfail, tr_pack, dev_cands = res
        for k, v in c_dropped.items():
            dropped[k] = dropped.get(k, 0) + v
        stats["dev"]["dropped_failures"] += c_dfail

        tr_sessions, tr_bytes, tr_repos, tr_resolved, tr_by_model, tr_trace_gz, tr_sess_gz, tr_tok_bytes, tr_lens = tr_pack
        if tr_sessions:
            f_tr, f_ss, f_tb = files["train"]
            f_tr.write(tr_trace_gz)
            f_ss.write(tr_sess_gz)
            f_tb.write(tr_tok_bytes)
            s = stats["train"]
            s["sessions"] += tr_sessions
            s["bytes"] += tr_bytes
            s["repos"].update(tr_repos)
            s["resolved"] += tr_resolved
            for m, cnt in tr_by_model.items():
                s["by_model"][m] = s["by_model"].get(m, 0) + cnt
            s["tokens"] += len(tr_tok_bytes) // 4
            tok_lens["train"].extend(tr_lens)

        for model, instance_id, repo_key, text_nbytes, trace_gz, sess_gz, tok_bytes, tlen in dev_cands:
            dedup_key = (model, instance_id)
            if dedup_key in taken:
                stats["dev"]["dropped_repeats"] = stats["dev"].get("dropped_repeats", 0) + 1
                continue
            taken.add(dedup_key)
            f_tr, f_ss, f_tb = files["dev"]
            f_tr.write(trace_gz)
            f_ss.write(sess_gz)
            s = stats["dev"]
            s["sessions"] += 1
            s["bytes"] += text_nbytes
            s["repos"].add(repo_key)
            s["resolved"] += 1
            s["by_model"][model] = s["by_model"].get(model, 0) + 1
            f_tb.write(tok_bytes)
            s["tokens"] += tlen
            tok_lens["dev"].append(tlen)

    max_inflight = max(6, n_workers * 3)
    pending = deque()
    with Pool(n_workers, initializer=_init_worker, initargs=(split_of, a.tokenizer)) as pool:
        for raw_chunk in _iter_line_chunks(in_path, limit=a.limit):
            while len(pending) >= max_inflight:
                consume(pending.popleft().get())
            pending.append(pool.apply_async(_process_chunk, (raw_chunk,)))
        while pending:
            consume(pending.popleft().get())

    empty_gz = _empty_gzip1()
    for sp, (f_tr, f_ss, f_tb) in files.items():
        if f_tr.tell() == 0:
            f_tr.write(empty_gz)
        if f_ss.tell() == 0:
            f_ss.write(empty_gz)
        f_tr.close()
        f_ss.close()
        f_tb.close()
        lens = np.asarray(tok_lens[sp], dtype=np.int64)
        off_arr = np.empty((len(lens), 2), dtype=np.int64)
        if len(lens):
            ends = np.cumsum(lens, dtype=np.int64)
            off_arr[:, 0] = ends - lens
            off_arr[:, 1] = ends
        np.save(out / sp / "offsets.npy", off_arr)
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
