"""Smooth row-equalized ALiBi + log-Fourier relative-position basis (`init-03/exp03-rel-smooth-alibi`).

Inkling 2 uses no RoPE; `rel_proj.weight` (`[rel_extent, d_rel]`, `role["kind"] == "rel_table"`,
MuonH-pinned) is its sole attention relative-position lookup table (`pos_bias = rel_states @ rel_proj^T`).
At reference initialization, all `rel_extent` lag rows are independent Gaussian noise (`Var(pos_bias) ~ 1.0`,
`5x-9x` step-0 content QK variance), and `~68%` of that 1024-lag white-noise subspace persists on
the MuonH sphere throughout training.

Replacing `rel_proj`'s left singular space with a QR-orthonormalized, row-equalized smooth
log-distance basis (`1`, `1 - 2*log_d`, `cos(m*pi*log_d)`, `sin(m*pi*log_d)` over
`log_d = log1p(d) / log1p(rel_extent - 1)`) aligned to `W_ref` via the sign-invariant `[d_rel, d_rel]`
Orthogonal Procrustes rotation `R_opt = U_m @ Vh_m` of `Q_orth^T @ W_ref` at exact reference Frobenius
norm (`0` norms changed) preserves full `±8` 1024-lag ALiBi decay capacity, matches NorMuonH's per-lag
row equalization, pairs cleanly with `seed` via `W_ref` (zero new RNG draws), and eliminates
high-frequency lag white noise.
"""

import math
import torch


def _smooth_rel_basis(rel_ext, d_rel, device):
    d = torch.arange(rel_ext, device=device, dtype=torch.float64)
    denom = max(1e-8, math.log1p(float(max(1, rel_ext - 1))))
    log_d = torch.log1p(d) / denom
    cols = [torch.ones_like(log_d), 1.0 - 2.0 * log_d]
    freq = 1
    while len(cols) < d_rel:
        cols.append(torch.cos(float(freq) * math.pi * log_d))
        if len(cols) < d_rel:
            cols.append(torch.sin(float(freq) * math.pi * log_d))
        freq += 1
    mat = torch.stack(cols[:d_rel], dim=1)
    q_mat, r_mat = torch.linalg.qr(mat, mode="reduced")
    signs = torch.sign(torch.diagonal(r_mat))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q_orth = q_mat * signs.unsqueeze(0)
    row_norms = q_orth.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    q_row_eq = q_orth / row_norms
    return q_orth, q_row_eq


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    cache = {}
    for name, param in model.named_parameters():
        if roles[name]["kind"] == "rel_table":
            rel_ext = int(param.shape[0])
            d_rel = int(param.shape[1])
            key = (rel_ext, d_rel)
            if key not in cache:
                cache[key] = _smooth_rel_basis(rel_ext, d_rel, param.device)
            q_orth, q_row_eq = cache[key]
            w_ref = param.double()
            ref_norm = w_ref.norm()
            proj = q_orth.T @ w_ref
            u_m, _, vh_m = torch.linalg.svd(proj, full_matrices=False)
            r_opt = u_m @ vh_m
            w_new = q_row_eq @ r_opt
            w_new.mul_(ref_norm / w_new.norm().clamp(min=1e-12))
            param.copy_(w_new.to(dtype=param.dtype))
