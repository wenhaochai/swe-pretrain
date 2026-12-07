"""Command-line entry point for scoring and running SWE-PreTrain ladder checkpoints.

Score a checkpoint on a session split (AgenticBPB = bpb_tool_args):
    python -m swe_pretrain.models score --ckpt /path/to/ckpt --sessions dev/sessions.jsonl.gz --out score.json --gpus 8

Generate a continuation from a prompt:
    python -m swe_pretrain.models generate --ckpt /path/to/ckpt --prompt-file prompt.txt --max-new-tokens 256
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from swe_pretrain.models import load, resolve_checkpoint_dir


def _cmd_score(args: argparse.Namespace) -> None:
    from swe_pretrain import score as scorer

    ckpt_dir = resolve_checkpoint_dir(args.ckpt)
    submission_dir = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    if args.no_fast_kernels:
        env["SWE_PRETRAIN_NO_FAST_KERNELS"] = "1"
        os.environ["SWE_PRETRAIN_NO_FAST_KERNELS"] = "1"
    res = scorer.run(
        submission=submission_dir,
        ckpt=ckpt_dir,
        sessions=args.sessions,
        out=args.out,
        gpus=args.gpus,
        limit=args.limit,
        env=env,
        causal=not args.no_causal,
    )
    summary = {k: v for k, v in res.items() if k != "causal"}
    summary["causal_max_diff"] = (res["causal"] or {}).get("max_diff")
    print(json.dumps(summary))


def _cmd_generate(args: argparse.Namespace) -> None:
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read()
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        prompt = sys.stdin.read()
    M = load(
        args.ckpt,
        device=args.device,
        use_fast_kernels=False if args.no_fast_kernels else None,
    )
    out = M.generate(
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        stop_on_tool_call=not args.no_stop_on_tool_call,
    )
    sys.stdout.write(out)
    if not out.endswith("\n"):
        sys.stdout.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m swe_pretrain.models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_score = sub.add_parser("score", help="Score a ladder checkpoint on a SWE-PreTrain session file")
    sp_score.add_argument("--ckpt", required=True, help="Local checkpoint folder or Hugging Face repo id")
    sp_score.add_argument("--sessions", required=True, help="Path to sessions.jsonl or sessions.jsonl.gz")
    sp_score.add_argument("--out", default=None, help="Optional JSON output path")
    sp_score.add_argument("--gpus", type=int, default=8, help="Number of GPUs (0 runs on CPU)")
    sp_score.add_argument("--limit", type=int, default=None, help="Optional session count limit")
    sp_score.add_argument("--no-causal", action="store_true", help="Skip the causal invariance check")
    sp_score.add_argument("--no-fast-kernels", action="store_true", help="Use plain PyTorch without Triton/FA3")
    sp_score.set_defaults(func=_cmd_score)

    sp_gen = sub.add_parser("generate", help="Run autoregressive generation from a ladder checkpoint")
    sp_gen.add_argument("--ckpt", required=True, help="Local checkpoint folder or Hugging Face repo id")
    sp_gen.add_argument("--prompt", default=None, help="Prompt string (reads stdin if neither --prompt nor --prompt-file is given)")
    sp_gen.add_argument("--prompt-file", default=None, help="UTF-8 text file holding the prompt")
    sp_gen.add_argument("--max-new-tokens", type=int, default=256)
    sp_gen.add_argument("--temperature", type=float, default=0.0)
    sp_gen.add_argument("--device", default="cuda")
    sp_gen.add_argument("--no-stop-on-tool-call", action="store_true")
    sp_gen.add_argument("--no-fast-kernels", action="store_true", help="Use plain PyTorch without Triton/FA3")
    sp_gen.set_defaults(func=_cmd_generate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
