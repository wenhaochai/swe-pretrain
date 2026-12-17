"""Dose point above the reference for sliding attention-branch parity: sliding post_attn_scale <- 8 * mlp_out_scale_init
(4.0 at the frozen constants), so the sliding attention : MLP start ratio is 8 instead of 4 (reference) or 1 (parity).
Everything else is the reference; no random numbers.
"""

import torch

RATIO = 8.0


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    target = RATIO * float(cfg["mlp_out_scale_init"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles.get(name)
            if (
                info is not None
                and info.get("kind") == "adam_scalar"
                and info.get("ref_init") == "attn_out_scale_init"
                and info.get("layer_kind") == "sliding"
            ):
                param.fill_(target)
