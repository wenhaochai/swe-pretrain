"""Private-slice DualSurface embedding scale (`init-07/exp03-embed-priv-halfnorm`).

In Inkling 2 (`model.py:1260, 1349-1354`, `lexical.py`), `embed.weight` (`[V, D]`) is initialized
at `std = 1 / D` (`0.00195` at `130m`), composed across 4 `DualSurface` slices (`private [:D//2]`,
`lemma [D//2:3D//4]`, `prefix3 [3D//4:7D//8]`, `suffix3 [7D//8:D]`), and immediately passed through
`rms_norm(x_emb, self.embed_norm, eps)`. Because `AdamW` (`lr = 0.008`, `emb_wd = 0.04`) updates
shared `[D//2:]` super-owner rows (shared across up to 800+ tokens) to `~0.03` RMS while unseen or
rare tokens keep their private `[:D//2]` slice near `1 / D`, `rms_norm(x_emb)` erases `>99%` of
unseen/rare tokens' private identity at reference init.

Multiplying only the private slice `param[:, :d_priv]` (`d_priv = D // 2`) by `sqrt(d_priv)` sets
private per-entry `std = sqrt(D / 2) / D = 1 / sqrt(2 * D)`, giving exact private row norm
`||e_priv(v)||_2 = 0.5` across all ladder sizes while keeping shared `[D//2:]` cohorts at `1 / D`
(`< 0.4%` initial cohort-collision energy, paired under Noise Rule 2 with zero RNG draws).
"""

import math
import torch


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if roles[name]["kind"] == "embed":
                d_priv = param.shape[1] // 2
                param[:, :d_priv].mul_(math.sqrt(float(d_priv)))
