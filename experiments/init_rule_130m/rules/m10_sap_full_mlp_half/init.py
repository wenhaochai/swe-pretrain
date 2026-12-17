"""`sliding_attn_scale_parity` + full-layer MLP write at the half log step.

`sliding_attn_scale_parity` (verbatim): sliding post_attn_scale <- mlp_out_scale_init.
Full part: full-layer post_mlp_scale <- mlp_out_scale_init * sqrt(mlp_out_scale_init / attn_out_scale_init), half of a
full post_mlp x (m/a) (16:1) log step; nominal full attn:MLP 8:1 in place of 4:1.
At step 0, `sliding_attn_scale_parity` shrinks the full layers' attention write (their values lose common mode) and so raises their MLP:attention
write ratio from 0.9-1.0 / 0.5-0.6 (L3 / L9, reference) to 1.3 / 1.2; this part brings it back to 0.66 / 0.58.
Tensor-disjoint from `sliding_attn_scale_parity`. No random numbers.
"""

import math

import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    a_init = float(cfg["attn_out_scale_init"])
    m_init = float(cfg["mlp_out_scale_init"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles.get(name)
            if info is None or info.get("kind") != "adam_scalar":
                continue
            if info.get("ref_init") == "attn_out_scale_init" and info.get("layer_kind") == "sliding":
                param.fill_(m_init)
            elif info.get("ref_init") == "mlp_out_scale_init" and info.get("layer_kind") == "full":
                param.fill_(m_init * math.sqrt(m_init / a_init))
