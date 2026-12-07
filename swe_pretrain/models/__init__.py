"""Inference-only loader for the SWE-PreTrain baseline and swarm-recipe model ladders.

Usage:
    from swe_pretrain.models import load

    M = load("/path/to/checkpoint", device="cuda")          # or a Hugging Face repo id
    out = M.generate(prompt, max_new_tokens=256)
"""
from __future__ import annotations

import json
import os

from swe_pretrain.models.baseline import Qwen3, load as load_baseline
from swe_pretrain.models.swarm_recipe import CopyTikTok, Inkling2Mini, load as load_swarm_recipe

__all__ = [
    "CopyTikTok",
    "Inkling2Mini",
    "Qwen3",
    "detect_ladder",
    "load",
    "load_baseline",
    "load_swarm_recipe",
    "resolve_checkpoint_dir",
]


def resolve_checkpoint_dir(ckpt_or_repo: str) -> str:
    """Resolve a local checkpoint directory, or download a Hugging Face repository id via `snapshot_download`."""
    expanded = os.path.expanduser(ckpt_or_repo)
    if os.path.isdir(expanded):
        return os.path.abspath(expanded)
    if "/" in ckpt_or_repo and not os.path.exists(expanded):
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=ckpt_or_repo)
    raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_or_repo}")


def detect_ladder(ckpt_dir: str) -> str:
    """Return `'swarm_recipe'` or `'baseline'` from `config.json` and tokenizer files in `ckpt_dir`."""
    cfg_path = os.path.join(ckpt_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    arch = str(model_cfg.get("arch", "")).lower()
    if arch == "inkling_2_mini" or "sliding_window_size" in model_cfg or os.path.isfile(os.path.join(ckpt_dir, "custom_tok.json")):
        return "swarm_recipe"
    return "baseline"


def load(
    ckpt_or_repo: str,
    device="cuda",
    use_fast_kernels: bool | None = None,
):
    """Auto-detect ladder architecture (`baseline` or `swarm_recipe`) and load the checkpoint."""
    ckpt_dir = resolve_checkpoint_dir(ckpt_or_repo)
    ladder = detect_ladder(ckpt_dir)
    if ladder == "swarm_recipe":
        return load_swarm_recipe(ckpt_dir, device=device, use_fast_kernels=use_fast_kernels)
    return load_baseline(ckpt_dir, device=device, use_fast_kernels=use_fast_kernels)
