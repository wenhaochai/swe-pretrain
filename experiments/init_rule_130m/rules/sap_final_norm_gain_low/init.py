"""Final norm gain ln(vocab) / sqrt(hidden), plus sliding-window attention-branch parity (post_attn_scale <- mlp_out_scale_init on sliding layers), preserving 32k full-attention BlockAttnRes dominance."""

import math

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
                and info.get("layer_kind") == "sliding"
            ):
                param.fill_(target)
        model.norm.data.fill_(math.log(float(cfg["vocab"])) / math.sqrt(float(cfg["hidden"])))
