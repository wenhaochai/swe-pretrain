"""Sliding attention at parity with the MLP (post_attn_scale 0.5), and the gain of the final norm 2.0 instead of 1.0."""
import math

import torch


def init_weights(model, cfg, seed):
    del seed
    mcfg = cfg["model_config"]
    s_a0 = float(mcfg.get("attn_out_scale_init", 2.0))
    s_m0 = float(mcfg.get("mlp_out_scale_init", 0.5))
    out_gain = math.sqrt(s_a0 / s_m0)
    roles = cfg["roles"]

    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles[name]
            if name == "norm":
                param.fill_(out_gain)
            elif name.endswith(".post_attn_scale") and info.get("layer_kind") == "sliding":
                param.fill_(s_m0)
