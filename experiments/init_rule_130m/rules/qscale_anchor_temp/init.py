"""GQA anchor-head unclipped geometric-midpoint query temperature initialization (`layers.*.q_scale`).

For every attention query-scale vector (`role["group"] == "adam"`, `role["kind"] == "adam_scalar"`,
`"qk_l2_clip" in role["follows"]`), sets the GQA anchor query head `r = 0` in each KV group
(`param.view(kv_heads, heads // kv_heads, head_dim)[:, 0, :]`) to the exact unclipped geometric midpoint
`sqrt(qk_l2_clip_threshold / sqrt(head_dim))`, leaving sibling query heads `r >= 1` and all `MuonH` /
`AdamH` matrix norms untouched (`0` RNG draws, `0` float literals, `0` tensor overlap with prior rules).
"""
import math
import torch


def init_weights(model, cfg, seed: int) -> None:
    del seed
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    rep = heads // kv_heads
    anchor_q_scale = math.sqrt(float(cfg["qk_l2_clip_threshold"]) / math.sqrt(float(head_dim)))
    roles = cfg["roles"]

    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles.get(name, {})
            if (
                role.get("group") == "adam"
                and role.get("kind") == "adam_scalar"
                and "qk_l2_clip" in role.get("follows", ())
            ):
                param.view(kv_heads, rep, head_dim)[:, 0, :] = anchor_q_scale
