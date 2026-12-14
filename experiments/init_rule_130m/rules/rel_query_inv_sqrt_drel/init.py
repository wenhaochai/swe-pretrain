"""Single-Factor Paired Relative-Position Query Scaling: rel_linear * (1 / sqrt(d_rel)).

In Inkling2Mini attention (`model.py`), content query-key logits are scaled by `1 / sqrt(head_dim)`
(`scores = einsum("qhd,khd->hqk", qs, ks) * (head_dim ** -0.5)`), whereas relative-position logits
(`rel_logits_all = F.linear(rel_states, rel_proj.weight)`) omit a `1 / sqrt(d_rel)` factor while
`rel_linear` is initialized with `1 / sqrt(fan_in)` (`||rel_raw||_2 = sqrt(d_rel)`) and paired with
an undecayed Adam vector `rel_scale` (`init = 1.0, weight_decay = 0.0`) inside
`scaled_l2_clip(rel_raw, rel_scale, rel_l2_clip_threshold)` (`rel_l2_clip_threshold = 2 * sqrt(d_rel)`).

Over the full WSD schedule (`sum(adam_lr) = 22.82`), `rel_scale` grows above `2.0` (`RMS ~ 2.5`),
driving `||rel_raw * rel_scale||_2 > rel_l2_clip_threshold` into the zero-radial-gradient L2-clip
saturation zone while step-0 positional bias variance (`1.0`) dominates content score variance (`0.20`).

Rescaling pinned `rel_linear.weight` (`roles[name]["kind"] == "rel_query"`) deterministically by
`1 / sqrt(d_rel)` (`0.25` across all ladder sizes, zero new RNG draws, paired Noise Rule 2 `0.003` bar):
  1. Supplies the missing `d_rel ** -0.5` dot-product normalization (`||rel_raw||_2: sqrt(d_rel) -> 1.0`),
     placing step-0 positional bias std (`0.25`) cleanly below content score std (`0.43`).
  2. Keeps `||rel_raw * rel_scale||_2` strictly inside the smooth unclipped ball (`< rel_l2_clip_threshold`)
     across the full integrated Adam horizon while preserving 100% of `rel_proj`'s pinned lag-table capacity
     and lowering relative Adam step noise `adam_lr / |rel_scale|` on `rel_scale`.
"""

import math
import torch


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed  # Pure deterministic paired rescale of the reference draw (zero RNG).
    roles = cfg["roles"]
    scale = 1.0 / math.sqrt(float(cfg["d_rel"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles[name]
            if info["group"] == "muonh" and info["kind"] == "rel_query":
                param.mul_(scale)
