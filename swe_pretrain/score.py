"""Multi-GPU session scorer for SWE-PreTrain submissions (AgenticBPB = bpb_tool_args).

  python -m swe_pretrain.score --submission DIR --ckpt OUT_DIR --sessions FILE.jsonl.gz --out RESULT.json [--gpus 8]
                         [--limit N]

The submission's model.py is imported from DIR and load(OUT_DIR, device) returns M. Sessions are split over
--gpus worker processes (one per GPU, CUDA_VISIBLE_DEVICES set; greedy by UTF-8 bytes). Each worker checks the
roundtrip detokenize(tokenize(text)) == text of every session it scores, scores it with swe_pretrain.bpb.token_bits, and
writes a part file; worker 0 also runs the causal check (swe_pretrain.bpb.causal_check) on a window of its longest session.

Ranked metric (AgenticBPB = bpb_tool_args): bits of tokens whose last character lies inside tool-call JSON arguments
(after stripping any leading <think>...</think> block in each assistant turn) divided by the UTF-8 byte length of
those argument spans. Every token is still predicted with the full earlier session context (prompts, thinking, and
tool responses included). Unranked diagnostic breakdowns (bpb, bpb_reply, bpb_tool_call, bpb_all) are also reported.
--gpus 0 runs one worker in this process on the CPU (tests).
"""
import argparse
from contextlib import ExitStack
import gzip
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repo root, for -m swe_pretrain.score


def read_sessions(path, limit=None):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append({"id": r["id"], "text": r["text"]})
                if limit and len(out) >= limit:
                    break
    return out


ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)


THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)


def assistant_spans(text):
    """[(char_start, char_end)] of the model-output parts of a chat-rendered session (content + its <|eot_id|>),
    without its leading <think>...</think> block (thinking is context, never scored)."""
    out = []
    for m in ASST_RE.finditer(text):
        a, b = m.span(1)
        t = THINK_RE.match(text, a, b)   # only a leading think block; a literal "<think>" later in a reply is scored
        if t:
            a = t.end()
        if b > a:
            out.append((a, b))
    return out


TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def tool_call_spans(text, spans):
    """[(start, end)] of the <tool_call>...</tool_call> blocks inside the scored spans; the rest of a scored span (reply text,
    newlines, the closing <|eot_id|>) is the reply."""
    return [t.span() for a, b in spans for t in TOOL_RE.finditer(text, a, b)]


ARGS_RE = re.compile(r"<tool_call>\n\{\"name\": \"[^\"]*\", \"arguments\": (.*?)\}\n</tool_call>", re.S)


def tool_args_spans(text, tool_spans):
    """[(start, end)] of the arguments of each tool call: the JSON after `"arguments": ` up to the closing brace of the
    call object. This defines the ranked AgenticBPB metric: surrounding tags, `{"name": ..., "arguments": `, and the
    closing `}` belong to the call shell and are excluded from the ranked span."""
    return [m.span(1) for a, b in tool_spans for m in ARGS_RE.finditer(text, a, b)]


def decode_offsets(M, ids, text):
    """Character (start, end) of each token by incremental decoding; None if the pieces do not rebuild text."""
    n = len(ids)
    st = np.zeros(n, np.int64)
    en = np.zeros(n, np.int64)
    pos = 0
    prefix = read = 0
    prev_text = ""
    pieces = []
    for i in range(n):
        new = M.detokenize(ids[prefix:i + 1])
        if len(new) > len(prev_text) and not new.endswith("�"):
            delta = new[len(prev_text):]
            st[read:i + 1] = pos
            pos += len(delta)
            en[read:i + 1] = pos
            pieces.append(delta)
            prefix, read = read, i + 1
            prev_text = M.detokenize(ids[prefix:read])
        # else: the token ends inside a character (or adds no text); it joins the next emitted piece
    st[read:] = pos
    en[read:] = pos
    if "".join(pieces) != text:
        return None
    return np.stack([st, en], 1)


def model_output_mask(text, offsets, spans):
    """Boolean per token: its last character lies inside an assistant span. offsets: [n, 2] character (start, end)."""
    if not spans or offsets is None or len(offsets) == 0:
        return np.zeros(0 if offsets is None else len(offsets), bool)
    starts = np.array([a for a, _ in spans]); ends = np.array([b for _, b in spans])
    last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offsets[:, 1] > offsets[:, 0])


def span_bytes(text, spans):
    return sum(len(text[a:b].encode("utf-8")) for a, b in spans)


def load_model(submission, ckpt, device):
    """Import <submission>/model.py (or the .py file `submission`) under a private name; call load(ckpt, device)."""
    submission = os.path.abspath(submission)
    ckpt = os.path.abspath(ckpt)
    path = submission if submission.endswith(".py") else os.path.join(submission, "model.py")
    sdir = os.path.dirname(path)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    spec = importlib.util.spec_from_file_location("swe_pretrain_submission_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    M = mod.load(ckpt, device)
    for attr in ("tokenize", "detokenize", "logits", "context", "bos_id"):
        if not hasattr(M, attr):
            raise AttributeError(f"model.load() returned an object without {attr}")
    return M


def assign(sessions, world):
    """Greedy split by bytes: rank -> list of session indices."""
    load = [0] * world
    parts = [[] for _ in range(world)]
    order = sorted(range(len(sessions)), key=lambda i: -len(sessions[i]["text"].encode("utf-8")))
    for i in order:
        r = int(np.argmin(load))
        parts[r].append(i)
        load[r] += len(sessions[i]["text"].encode("utf-8"))
    return [sorted(p) for p in parts]


def worker(submission, ckpt, sessions_path, rank, world, part_out, limit=None, device=None, causal=True):
    import torch
    from swe_pretrain.bpb import causal_check, token_bits
    t0 = time.time()
    if device is None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    sessions = read_sessions(sessions_path, limit)
    mine = assign(sessions, world)[rank]
    M = load_model(submission, ckpt, device)
    if hasattr(M, "eval"):
        try:
            M.eval()
        except Exception:
            pass
    res = {"rank": rank, "sessions": 0, "bits": 0.0, "bytes": 0, "bits_all": 0.0, "bytes_all": 0, "tokens": 0,
           "scored_tokens": 0, "model_tokens": 0, "bits_tool": 0.0, "bytes_tool": 0, "bits_args": 0.0, "bytes_args": 0,
           "roundtrip_failures": [],
           "offset_failures": [], "per_session": []}
    first_ids = None
    for i in mine:
        s = sessions[i]
        text = s["text"]
        ids = list(M.tokenize(text))
        if M.detokenize(ids) != text:
            res["roundtrip_failures"].append(s["id"])
        if first_ids is None or len(ids) > len(first_ids):   # the causal check uses the longest session
            first_ids = ids
        b = token_bits(M, ids, device)
        ok = ~np.isnan(b)
        nb = len(text.encode("utf-8"))
        spans = assistant_spans(text)
        off = (np.asarray(M.token_offsets(text), np.int64).reshape(-1, 2) if hasattr(M, "token_offsets")
               else decode_offsets(M, ids, text))
        if off is None or len(off) != len(ids):
            res["offset_failures"].append(s["id"])
            mo = np.zeros(len(ids), bool)
            mt = ma = mo
        else:
            mo = model_output_mask(text, off, spans)
            tcs = tool_call_spans(text, spans)
            mt = mo & model_output_mask(text, off, tcs) if tcs else np.zeros(len(ids), bool)
            ags = tool_args_spans(text, tcs)
            ma = mt & model_output_mask(text, off, ags) if ags else np.zeros(len(ids), bool)
        failed = off is None or len(off) != len(ids)   # no offsets: nothing of this session enters the model-output totals
        mb = 0 if failed else span_bytes(text, spans)
        tb = 0 if failed else span_bytes(text, tool_call_spans(text, spans))
        ab = 0 if failed else span_bytes(text, tool_args_spans(text, tool_call_spans(text, spans)))
        res["sessions"] += 1
        res["bits_all"] += float(b[ok].sum())
        res["bytes_all"] += nb
        res["bits"] += float(b[ok & mo].sum())
        res["bytes"] += mb
        res["bits_tool"] += float(b[ok & mt].sum())
        res["bytes_tool"] += tb
        res["bits_args"] += float(b[ok & ma].sum())
        res["bytes_args"] += ab
        res["tokens"] += len(ids)
        res["scored_tokens"] += int(ok.sum())
        res["model_tokens"] += int((ok & mo).sum())
        res["per_session"].append({"id": s["id"], "bits": float(b[ok & mo].sum()), "bytes": mb,
                                   "bits_all": float(b[ok].sum()), "bytes_all": nb, "tokens": len(ids)})
    if rank == 0 and causal:
        ids = first_ids if first_ids is not None else list(M.tokenize(sessions[0]["text"]))
        res["causal"] = causal_check(M, ids, device)
    res["seconds"] = time.time() - t0
    if part_out:
        with open(part_out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(part_out + ".tmp", part_out)
    return res


def aggregate(parts, gpus, seconds):
    bits = sum(p["bits"] for p in parts)
    nbytes = sum(p["bytes"] for p in parts)
    bits_all = sum(p["bits_all"] for p in parts)
    bytes_all = sum(p["bytes_all"] for p in parts)
    offset_failures = sum(len(p.get("offset_failures", [])) for p in parts)
    rt = [x for p in parts for x in p["roundtrip_failures"]]
    causal = next((p["causal"] for p in parts if "causal" in p), None)
    bt = sum(p.get("bits_tool", 0.0) for p in parts); nt = sum(p.get("bytes_tool", 0) for p in parts)
    ba = sum(p.get("bits_args", 0.0) for p in parts); na = sum(p.get("bytes_args", 0) for p in parts)
    return {"bpb": bits / nbytes if nbytes else float("nan"), "bits": bits, "bytes": nbytes,
            "bpb_tool_args": ba / na if na else float("nan"), "bits_tool_args": ba, "bytes_tool_args": na,
            "bpb_tool_call": bt / nt if nt else float("nan"), "bits_tool_call": bt, "bytes_tool_call": nt,
            "bpb_reply": (bits - bt) / (nbytes - nt) if nbytes > nt else float("nan"), "bits_reply": bits - bt,
            "bytes_reply": nbytes - nt,
            "bpb_all": bits_all / bytes_all if bytes_all else float("nan"), "bits_all": bits_all, "bytes_all": bytes_all,
            "model_tokens": sum(p.get("model_tokens", 0) for p in parts), "offset_failures": offset_failures,
            "offsets_check": offset_failures == 0,
            "tokens": sum(p["tokens"] for p in parts), "scored_tokens": sum(p["scored_tokens"] for p in parts),
            "sessions": sum(p["sessions"] for p in parts), "roundtrip_check": not rt, "roundtrip_failures": len(rt),
            "causal_check": bool(causal and causal["ok"]), "causal": causal, "gpus": gpus, "seconds": seconds,
            "worker_seconds": [round(p["seconds"], 1) for p in parts]}


def run(submission, ckpt, sessions, out, gpus=8, limit=None, timeout=None, env=None, causal=True, log=None):
    """Score on `gpus` worker processes (0: in-process on CPU). Returns the result dict (also written to out)."""
    t0 = time.time()
    submission = os.path.abspath(submission)
    ckpt = os.path.abspath(ckpt)
    sessions = os.path.abspath(sessions)
    out = os.path.abspath(out) if out else None
    if gpus == 0:
        import torch
        parts = [worker(submission, ckpt, sessions, 0, 1, None, limit, torch.device("cpu"), causal)]
    else:
        with ExitStack() as stack:
            if out:
                pdir = out + ".parts"
                os.makedirs(pdir, exist_ok=True)
            else:
                pdir = stack.enter_context(tempfile.TemporaryDirectory(prefix="swe_pretrain_score_"))
            procs = []
            for r in range(gpus):
                e = dict(env if env is not None else os.environ)
                e["CUDA_VISIBLE_DEVICES"] = str(r)
                e["PYTHONPATH"] = HERE + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
                part_path = os.path.join(pdir, f"part{r}.json")
                cmd = [sys.executable, "-m", "swe_pretrain.score", "--worker", "--submission", submission, "--ckpt", ckpt,
                       "--sessions", sessions, "--rank", str(r), "--world", str(gpus), "--part", part_path]
                if limit:
                    cmd += ["--limit", str(limit)]
                if not causal:
                    cmd += ["--no-causal"]
                procs.append(subprocess.Popen(cmd, env=e, cwd=pdir, stdout=log, stderr=subprocess.STDOUT if log else None))
            codes = []
            for p in procs:
                try:
                    codes.append(p.wait(timeout=None if timeout is None else max(1, timeout - (time.time() - t0))))
                except subprocess.TimeoutExpired:
                    for q in procs:
                        q.kill()
                    raise TimeoutError(f"scoring exceeded {timeout} s")
            if any(codes):
                raise RuntimeError(f"score workers failed with exit codes {codes}")
            parts = []
            for r in range(gpus):
                with open(os.path.join(pdir, f"part{r}.json")) as pf:
                    parts.append(json.load(pf))
    res = aggregate(parts, gpus, time.time() - t0)
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--part", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.submission, a.ckpt, a.sessions, a.rank, a.world, a.part, a.limit, causal=not a.no_causal)
        return
    res = run(a.submission, a.ckpt, a.sessions, a.out, a.gpus, a.limit, causal=not a.no_causal)
    print(json.dumps({k: v for k, v in res.items() if k != "causal"} | {"causal_max_diff": (res["causal"] or {}).get("max_diff")}))


if __name__ == "__main__":
    main()
