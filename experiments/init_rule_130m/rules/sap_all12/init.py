"""Strength / which-tensors ablation (init-25) of init-05's sliding attention-branch parity
(`init-05/exp06-sliding-attn-scale-parity@f91602e`, 300m 0.14225): post_attn_scale <- mlp_out_scale_init on every layer, full layers included (the full layers are not spared).
Everything else is init-05's rule verbatim; no random numbers.
"""

import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    target = float(cfg["mlp_out_scale_init"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles.get(name)
            if (
                info is not None
                and info.get("kind") == "adam_scalar"
                and info.get("ref_init") == "attn_out_scale_init"
            ):
                param.fill_(target)
