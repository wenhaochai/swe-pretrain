"""The SWE-PreTrain judge: end-to-end training and evaluation runner.

  python -m swe_pretrain.judge --mode train --submission DIR --data DIR --out DIR [--seeds 0]
  python -m swe_pretrain.judge --mode final --submission DIR --data DIR --heldout DIR --out DIR [--seeds 0,1]

Per seed: the submission directory is copied to <out>/seed<s>/code and run there in a subprocess,
  torchrun --standalone --nproc_per_node=8 train.py --data <out>/data --out <out>/seed<s>/run --seed <s>
where <out>/data holds only train/, dev/, and tokenizer/ (symlinks). The process group is killed at the wall cap
(budget + 600 s, 1500 s by default). The run's clock.jsonl must come from the judge's swe_pretrain/clock.py (sha256) and
its clocked total may exceed the budget by at most its last step. Then model.py's load(<run>, device) is scored via
swe_pretrain.score:
  train  dev AgenticBPB (dev_bpb_tool_args) of seed 0 (or mean across --seeds when >1) -> result.json
  final  held-out AgenticBPB (bpb_tool_args_mean) of each seed (held-out is read only after training ends) and dev BPB
         -> result.json
Budget: $SWE_PRETRAIN_TRAIN_SECONDS (900); wall cap: $SWE_PRETRAIN_WALL_SECONDS (budget + 600). --nproc and --score-gpus (8, 8)
exist for tests (--score-gpus 0 scores on the CPU in this process).
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

from swe_pretrain import clock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE_TIMEOUT = 3600


def _log(msg, f=None):
    line = f"[judge {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f is not None:
        f.write(line + "\n")
        f.flush()


def prepare_code(submission, dst):
    """Copy the submission; refuse one that ships its own SWE-PreTrain package (it would shadow the judge's clock)."""
    for name in ("swe_pretrain", "swe_pretrain.py"):
        if os.path.exists(os.path.join(submission, name)):
            raise ValueError(f"the submission must not contain {name}: the judge provides swe_pretrain")
    for name in ("train.py", "model.py"):
        if not os.path.isfile(os.path.join(submission, name)):
            raise FileNotFoundError(f"the submission has no {name}")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(submission, dst, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    return dst


def data_view(data, dst):
    """<dst>/{train,dev} -> the data's train and dev; nothing else (held-out stays out of the training run)."""
    os.makedirs(dst, exist_ok=True)
    for sp in ("train", "dev"):
        src = os.path.join(os.path.abspath(data), sp)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"no {src}")
        link = os.path.join(dst, sp)
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(src, link)
    tok = os.path.join(os.path.abspath(data), "tokenizer")
    if os.path.isdir(tok) and not os.path.exists(os.path.join(dst, "tokenizer")):
        os.symlink(tok, os.path.join(dst, "tokenizer"))
    return dst


def child_env(run_dir, budget):
    e = {k: v for k, v in os.environ.items() if not k.startswith("SWE_PRETRAIN_")}
    py_path = HERE + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.update(SWE_PRETRAIN_OUT=run_dir, SWE_PRETRAIN_TRAIN_SECONDS=str(budget), PYTHONPATH=py_path, PYTHONUNBUFFERED="1",
             HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
             # Run W&B offline inside the judge so telemetry uploads never block training
             WANDB_MODE="offline")
    e.setdefault("OMP_NUM_THREADS", "8")
    return e


def train_one(code, data, run_dir, seed, nproc, budget, wall_cap, logf):
    """Run train.py under the limits; returns {train_seconds, wall_seconds, steps, clock, ...}; raises on failure."""
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", "train.py",
           "--data", data, "--out", run_dir, "--seed", str(seed)]
    _log(f"train seed {seed}: {' '.join(cmd[2:])} (budget {budget:.0f} s, wall cap {wall_cap:.0f} s)", logf)
    t0 = time.time()
    with open(os.path.join(run_dir, "train.log"), "w") as out:
        p = subprocess.Popen(cmd, cwd=code, env=child_env(run_dir, budget), stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            code_ = p.wait(timeout=wall_cap)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise TimeoutError(f"train.py exceeded the wall cap of {wall_cap:.0f} s")
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)   # leftover children of the run
            except ProcessLookupError:
                pass
    wall = time.time() - t0
    if code_ != 0:
        raise RuntimeError(f"train.py exited with code {code_} after {wall:.0f} s (see {run_dir}/train.log)")
    cpath = os.path.join(run_dir, "clock.jsonl")
    if not os.path.exists(cpath):
        raise RuntimeError("no clock.jsonl: the training loop must use swe_pretrain.clock")
    c = clock.read(cpath)
    if c["clock_sha256"] != clock.source_sha256():
        raise RuntimeError("clock.jsonl was not written by the judge's swe_pretrain/clock.py")
    if c["budget"] != budget:
        raise RuntimeError(f"the run's clock budget {c['budget']} differs from the judge's {budget}")
    if c["steps"] == 0:
        raise RuntimeError("clock.jsonl has no steps")
    if c["total"] - c["last_dt"] >= budget:
        raise RuntimeError(f"clocked {c['total']:.1f} s: steps went on after the budget of {budget:.0f} s")
    _log(f"train seed {seed}: {c['steps']} steps, clocked {c['total']:.1f} s, wall {wall:.0f} s", logf)
    return {"train_seconds": c["total"], "wall_seconds": wall, "steps": c["steps"], "loop_span": c["loop_span"],
            "clock_ended": c["ended"], "last_step_seconds": c["last_dt"]}


def score_split(code, run_dir, sessions, out_json, gpus, logf, causal=True):
    from swe_pretrain import score
    _log(f"score {sessions} on {gpus or 'cpu'} gpus", logf)
    with open(out_json + ".log", "w") as lg:
        r = score.run(code, run_dir, sessions, out_json, gpus=gpus, timeout=SCORE_TIMEOUT, log=lg if gpus else None,
                      causal=causal)
    _log(f"  bpb {r['bpb']:.5f} (reply {r.get('bpb_reply', float('nan')):.5f}, tool calls {r.get('bpb_tool_call', float('nan')):.5f}, tool args {r.get('bpb_tool_args', float('nan')):.5f}; {r['sessions']} sessions, {r['tokens']} tokens, {r['seconds']:.0f} s), roundtrip "
         f"{r['roundtrip_check']}, causal {r['causal_check']}", logf)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "final"], required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--data", required=True, help="dir with train/ and dev/")
    ap.add_argument("--heldout", default=None, help="dir with sessions.jsonl.gz (final mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None, help="train: 0; final: 0,1")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--score-gpus", type=int, default=8)
    a = ap.parse_args()
    seeds = [int(s) for s in (a.seeds or ("0" if a.mode == "train" else "0,1")).split(",")]
    if a.mode == "final" and not a.heldout:
        ap.error("--mode final needs --heldout")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    budget = clock.budget_seconds()
    wall_cap = float(os.environ.get("SWE_PRETRAIN_WALL_SECONDS", budget + 600))
    logf = open(os.path.join(out, "judge.log"), "a")
    t_all = time.time()
    res = {"mode": a.mode, "submission": os.path.abspath(a.submission), "seeds": {}, "budget": budget,
           "wall_cap": wall_cap, "ok": False, "error": None}
    try:
        data = data_view(a.data, os.path.join(out, "data"))
        for s in seeds:
            sd = os.path.join(out, f"seed{s}")
            code = prepare_code(os.path.abspath(a.submission), os.path.join(sd, "code"))
            run_dir = os.path.join(sd, "run")
            r = {"seed": s}
            res["seeds"][str(s)] = r
            r.update(train_one(code, data, run_dir, s, a.nproc, budget, wall_cap, logf))
            if a.mode == "train":
                d = score_split(code, run_dir, os.path.join(data, "dev", "sessions.jsonl.gz"),
                                os.path.join(sd, "dev_score.json"), a.score_gpus, logf)
                r.update(dev_bpb=d["bpb"], dev_bpb_reply=d.get("bpb_reply"), dev_bpb_tool_call=d.get("bpb_tool_call"),
                         dev_bpb_tool_args=d.get("bpb_tool_args"),
                         dev_bpb_all=d.get("bpb_all"), roundtrip_check=d["roundtrip_check"],
                         offsets_check=d.get("offsets_check", True), causal_check=d["causal_check"],
                         causal_max_diff=d["causal"]["max_diff"] if d["causal"] else None)
            else:
                h = score_split(code, run_dir, os.path.join(os.path.abspath(a.heldout), "sessions.jsonl.gz"),
                                os.path.join(sd, "heldout_score.json"), a.score_gpus, logf)
                d = score_split(code, run_dir, os.path.join(data, "dev", "sessions.jsonl.gz"),
                                os.path.join(sd, "dev_score.json"), a.score_gpus, logf, causal=False)
                r.update(bpb=h["bpb"], bpb_reply=h.get("bpb_reply"), bpb_tool_call=h.get("bpb_tool_call"),
                         bpb_tool_args=h.get("bpb_tool_args"),
                         dev_bpb_tool_args=d.get("bpb_tool_args"), bpb_all=h.get("bpb_all"), dev_bpb=d["bpb"],
                         dev_bpb_all=d.get("bpb_all"),
                         roundtrip_check=h["roundtrip_check"] and d["roundtrip_check"],
                         offsets_check=h.get("offsets_check", True) and d.get("offsets_check", True),
                         causal_check=h["causal_check"], causal_max_diff=h["causal"]["max_diff"] if h["causal"] else None)
        S = [res["seeds"][str(s)] for s in seeds]
        res["train_seconds"] = [x["train_seconds"] for x in S] if len(S) > 1 else S[0]["train_seconds"]
        res["roundtrip_check"] = all(x["roundtrip_check"] for x in S)
        res["causal_check"] = all(x["causal_check"] for x in S)
        res["offsets_check"] = all(x.get("offsets_check", True) for x in S)
        if a.mode == "train":
            if len(S) == 1:
                res["dev_bpb"] = S[0]["dev_bpb"]
                res["dev_bpb_reply"] = S[0].get("dev_bpb_reply")
                res["dev_bpb_tool_call"] = S[0].get("dev_bpb_tool_call")
                res["dev_bpb_tool_args"] = S[0].get("dev_bpb_tool_args")
                res["dev_bpb_all"] = S[0].get("dev_bpb_all")
            else:
                for x in S:
                    res[f"dev_bpb_seed{x['seed']}"] = x["dev_bpb"]
                    if x.get("dev_bpb_tool_args") is not None:
                        res[f"dev_bpb_tool_args_seed{x['seed']}"] = x["dev_bpb_tool_args"]
                for k in ("dev_bpb", "dev_bpb_reply", "dev_bpb_tool_call", "dev_bpb_tool_args", "dev_bpb_all"):
                    if all(x.get(k) is not None for x in S):
                        m = sum(x[k] for x in S) / len(S)
                        res[k] = m
                        res[k + "_mean"] = m
                    else:
                        res[k] = None
        else:
            for x in S:
                res[f"bpb_seed{x['seed']}"] = x["bpb"]
                if x.get("bpb_tool_args") is not None:
                    res[f"bpb_tool_args_seed{x['seed']}"] = x["bpb_tool_args"]
            res["bpb_mean"] = sum(x["bpb"] for x in S) / len(S)
            for k in ("bpb_reply", "bpb_tool_call", "bpb_tool_args", "dev_bpb_tool_args"):
                if all(x.get(k) is not None for x in S):
                    res[k + "_mean"] = sum(x[k] for x in S) / len(S)
            res["bpb_all_mean"] = sum(x.get("bpb_all") or 0 for x in S) / len(S)
            res["dev_bpb_mean"] = sum(x["dev_bpb"] for x in S) / len(S)
        res["ok"] = res["roundtrip_check"] and res["causal_check"] and res["offsets_check"]
        if not res["ok"]:
            res["error"] = ("roundtrip check failed" if not res["roundtrip_check"] else
                            "token offsets do not rebuild the text" if not res["offsets_check"] else "causal check failed")
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc(file=logf)
        _log(f"FAILED: {res['error']}", logf)
    res["wall_seconds"] = time.time() - t_all
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    _log(f"result: ok={res['ok']} " + ", ".join(f"{k}={res[k]:.5f}" for k in ("dev_bpb_tool_args", "bpb_tool_args_mean", "dev_bpb", "bpb_mean") if
                                               isinstance(res.get(k), float)), logf)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
