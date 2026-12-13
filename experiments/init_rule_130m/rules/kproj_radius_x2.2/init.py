"""exp01 (`k-sconv-comp`): Exact analytical short-conv variance compensation for `k_proj.weight`.

Structural mechanism:
- In Inkling 2 Mini, `q_proj` is followed by Adam gain `q_scale` (init 1.0) and `qk_l2_clip = 2 * sqrt(head_dim)`,
  producing per-head `||q||_2 ≈ sqrt(Var(TN) * head_dim)` (half of `qk_l2_clip`).
- `k_proj` has NO `k_scale`, its Frobenius norm `||W_k||_F` is strictly pinned by MuonH for the entire run, and in
  sliding layers `input_layernorm` is shared across `q_in = k_in = v_in`.
- Immediately after `k_proj`, keys pass through causal short convolutions whose fixed denominators assume unit-variance
  taps:
    * Sliding layers (`static_sconv`): `(x + sum_{j=0}^{K-1} w_j x_{-j}) / sqrt(1 + K)` with `w_j ~ TN(-3,3) * sigma`
      (`sigma = sconv_init_std = 0.02`), attenuating `k` RMS by `sqrt((1 + K * Var(TN) * sigma^2) / (1 + K)) ≈ 1/2.234`.
    * Full layers (`dynamic_sconv`): `(x + sum_{j=0}^{K-1} (w_st_j + w_dyn_j) x_{-j}) / sqrt(1 + 2K)` with `w_st_j = 0`
      and `Var(w_dyn_j) = Var(TN)`, attenuating `k` RMS by `sqrt((1 + K * Var(TN)) / (1 + 2K)) ≈ 1/1.356`.
- Preserving the exact reference initial directions (`p.mul_(...)` after reference init), we rescale only `k_proj.weight`
  (`role["kind"] == "key"`) by the exact analytical inverse attenuation factor so `E[||k||_2] == E[||q||_2]` across both
  layer kinds and all ladder sizes (`130m`, `300m`, `520m`, `1_2b`), restoring symmetric 2x headroom below `qk_l2_clip`
  and balancing initial QK content logits (`std ≈ 0.97`) with relative-position bias and sink logits.
"""
import math

import torch


def _trunc_normal_var(clip: float = 3.0) -> float:
    phi = math.exp(-0.5 * clip * clip) / math.sqrt(2.0 * math.pi)
    erf = math.erf(clip / math.sqrt(2.0))
    return 1.0 - (2.0 * clip * phi) / erf


def init_weights(model, cfg, seed):
    var_tn = _trunc_normal_var(3.0)
    k_taps = float(cfg["sconv_kernel_size"])
    sconv_std = float(cfg["sconv_init_std"])

    k_mult_sliding = math.sqrt((1.0 + k_taps) / (1.0 + k_taps * var_tn * (sconv_std * sconv_std)))
    k_mult_full = math.sqrt((1.0 + 2.0 * k_taps) / (1.0 + k_taps * var_tn))

    roles = cfg["roles"]
    for name, param in model.named_parameters():
        role = roles[name]
        if role["kind"] == "key" and role["group"] == "muonh":
            mult = k_mult_sliding if role["layer_kind"] == "sliding" else k_mult_full
            param.mul_(mult)
