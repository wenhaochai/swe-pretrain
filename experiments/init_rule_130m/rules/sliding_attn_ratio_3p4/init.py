"""Dose point: the start ratio of the sliding attention branch to the MLP branch is 3.4 (post_attn_scale 1.7), between 4 (reference) and 1 (parity).
Everything else is the reference; no random numbers.
"""

import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    target = 3.4 * float(cfg["mlp_out_scale_init"])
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
