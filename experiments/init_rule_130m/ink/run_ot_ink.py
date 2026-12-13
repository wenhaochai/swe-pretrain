#!/usr/bin/env python3
"""Drive one Inkling 2 Mini overtrain run inside a resumable job.

    python run_ot_ink.py --size 130m --run STORE_RUN_DIR --curve CURVE.jsonl [-- train_ot_ink args]

Scores pending `RUN/eval/step_*` checkpoints on Dev via `live/nanotb/score.py` (`causal=True, dump='all'`) on 8 GPUs,
trains the next segment via `train_ot_ink.py`, and repeats.
Exit codes (resumable runs):
  0  = all steps trained and all 10 Dev evals scored
  99 = out of time, requeue/resume on next host
  1  = failure
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = HERE
while REPO != "/" and not os.path.isdir(os.path.join(REPO, "live")):
    REPO = os.path.dirname(REPO)
if not os.path.isdir(os.path.join(REPO, "live")):
    REPO = os.path.dirname(os.path.dirname(HERE))
LIVE = os.path.join(REPO, "live")
DEV_SESSIONS = "data/dev/sessions.jsonl.gz"
PY = sys.executable


def log(*a):
    print(time.strftime("%F %T"), "run_ot_ink:", *a, flush=True)


def scored_steps(curve: str) -> set[int]:
    if not os.path.exists(curve):
        return set()
    return {json.loads(line)["step"] for line in open(curve, encoding="utf-8") if line.strip()}


def score_one(d: str, curve: str, size: str, limit: int | None, gpus: int = 8) -> float:
    if LIVE not in sys.path:
        sys.path.insert(0, LIVE)
    from nanotb import score  # live/nanotb

    version = os.path.realpath(os.path.join(LIVE, "nanotb"))
    meta = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))["meta"]
    out = os.path.join(d, "dev_score.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = LIVE
    t0 = time.time()
    with open(out + ".log", "w", encoding="utf-8") as lg:
        r = score.run(
            os.path.join(HERE, "code"),
            d,
            DEV_SESSIONS,
            out,
            gpus=gpus,
            limit=limit,
            env=env,
            causal=True,
            log=lg,
            dump="all",
        )
    if not r.get("roundtrip_check") or not r.get("causal_check"):
        log("FATAL: roundtrip_check or causal_check failed:", r)
        sys.exit(1)
    row = {
        "size": size,
        "step": meta["step"],
        "tokens_seen": meta["tokens_seen"],
        "frac": meta["step"] / meta["total_steps"],
        "bpb_tool_args": r.get("bpb_tool_args"),
        "bpb": r["bpb"],
        "bpb_all": r.get("bpb_all"),
        "bpb_reply": r.get("bpb_reply"),
        "bpb_tool_call": r.get("bpb_tool_call"),
        "sessions": r["sessions"],
        "tokens": r["tokens"],
        "roundtrip_check": r["roundtrip_check"],
        "causal_check": r["causal_check"],
        "score_seconds": round(time.time() - t0, 1),
        "dump_seconds": r.get("dump_seconds"),
        "ckpt": d,
        "scorer": version,
        "limit": limit,
        "scored_at": time.strftime("%FT%T"),
    }
    with open(curve, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log("scored", json.dumps(row))
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--curve", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--score_limit", type=int, default=None)
    ap.add_argument("--score_est_s", type=float, default=900.0)
    ap.add_argument("--min_train_s", type=float, default=1800.0)
    ap.add_argument("--max_segments", type=int, default=100)
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    os.makedirs(a.run, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.curve)), exist_ok=True)
    end = float(os.environ.get("SLURM_JOB_END_TIME") or (time.time() + 86400.0)) - 120.0
    log(f"size {a.size} run {a.run}; {(end - time.time()) / 3600.0:.2f} h until job end")

    fails = 0
    for seg in range(a.max_segments):
        done = scored_steps(a.curve)
        for d in sorted(glob.glob(os.path.join(a.run, "eval", "step_*"))):
            if d.endswith(".tmp") or int(d.rsplit("_", 1)[1]) in done:
                continue
            if end - time.time() < a.score_est_s:
                log("no time to score", d)
                sys.exit(99)
            score_one(d, a.curve, a.size, a.score_limit, gpus=a.gpus)

        plan_p = os.path.join(a.run, "plan.json")
        plan = json.load(open(plan_p, encoding="utf-8")) if os.path.exists(plan_p) else None
        mp = os.path.join(a.run, "ckpt", "latest", "meta.json")
        step = int(json.load(open(mp, encoding="utf-8"))["step"]) if os.path.exists(mp) else 0
        if plan and step >= int(plan["total_steps"]):
            missing = [e for e in plan["eval_steps"] if e not in scored_steps(a.curve)]
            if not missing:
                log(f"DONE: {step} steps, all {len(plan['eval_steps'])} evals scored")
                sys.exit(0)
            log("finished training but evals unscored and no checkpoint dir:", missing)
            sys.exit(1)

        if end - time.time() < a.min_train_s:
            log("too little time for a training segment")
            sys.exit(99)

        cmd = [
            PY,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={a.gpus}",
            os.path.join(HERE, "train_ot_ink.py"),
            "--size",
            a.size,
            "--run",
            a.run,
            "--deadline",
            str(end - a.score_est_s),
        ] + rest
        log("segment", seg, "from step", step, ":", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            fails += 1
            log("train_ot_ink exit", rc, f"(failure {fails} of 2 allowed per job start)")
            if fails > 2:
                sys.exit(1)
            continue
        step2 = int(json.load(open(mp, encoding="utf-8"))["step"]) if os.path.exists(mp) else 0
        if step2 == step:
            log("segment made no progress")
            sys.exit(1 if end - time.time() > a.min_train_s else 99)

    sys.exit(99)


if __name__ == "__main__":
    main()
