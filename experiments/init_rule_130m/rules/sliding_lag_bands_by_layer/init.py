"""Line 7 (Routing): GQA-Antithetic Dyadic Causal Pyramid (`rel_proj.weight` + `rel_linear.weight`).

Zero-constant, exact-norm (`1.000000x` Frobenius on every 2D matrix) step-0 routing rule on
sliding-attention layers (`blk.is_sliding == True`):

  1. Intra-Chunk Dyadic Causal Pyramid (`blk.rel_proj.weight`, shape `[rel_ext, d_rel]`):
     Within each `C = n_layers_per_attn_res_block` (`= 3`) residual chunk, sliding layer `l` has
     intra-chunk index `m = l % C in {0, 1, 2}` and target causal lag band `[2^m, 2^{m+1})`
     (`m=0: lag 1`, `m=1: lags 2..3`, `m=2: lags 4..7`, composing `1 + 2 + 4 = 7` tokens of causal
     context across every 3-layer chunk before `BlockAttnRes` banks the chunk summary).
     Column `0` is set to the zero-mean causal contrast (`+1/sqrt(2^m)` on `[2^m, 2^{m+1})`,
     `-1/sqrt(2^m)` on `[0, 2^m)`, `0` on `[2^{m+1}, rel_ext)`) at the exact equipartition column
     norm `||P_ref||_F / sqrt(d_rel)`, and columns `1..d_rel-1` are rescaled to preserve the exact
     reference Frobenius norm (`||P||_F == ||P_ref||_F`, equal column norms across all `d_rel` modes).

  2. Antithetic GQA Sibling Role Split (`blk.rel_linear.weight`, shape `[H * d_rel, D]`):
     Reshaped by GQA KV group as `[KV, rep, d_rel, D]` (`rep = H // KV`), each group's total mode-0
     squared norm `E_{g,0} = sum_{r=0}^{rep-1} ||W_{g,r,0}||_2^2` is pooled onto the antithetic
     causal sibling pair `(r = 0, r = 1)` along their natural difference direction
     `u_g = (W_{g,0,0} - W_{g,1,0}) / ||W_{g,0,0} - W_{g,1,0}||_2`:
       W_{g,0,0} = +sqrt(0.5 * E_{g,0}) * u_g,
       W_{g,1,0} = -sqrt(0.5 * E_{g,0}) * u_g,
       W_{g,r>=2,0} = 0,
     preserving exact per-group and full-matrix Frobenius norm (`||W||_F == ||W_ref||_F`). For every
     token and every RNG seed, one sibling in `(r=0, r=1)` routes positively to `[2^m, 2^{m+1})`,
     eliminating the cross-seed polarity lottery while decoupling content siblings `r >= 2` from mode 0.

All branch scales (`post_attn_scale`, `post_mlp_scale`), norm gains, `rel_scale` (`== 1.0`, zero
carrier-rate change), `res_query` (`== 0.0`, exact `1/K` chunk weights), attention sinks, content
Q/K/V/O projections, MLPs, embeddings, and full-attention layers remain 100% untouched.
"""

import math
import torch


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed  # Deterministic geometric transform of the reference draw (zero RNG calls, zero fitted constants).
    d_rel = int(cfg["d_rel"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    rep = heads // kv_heads
    chunk = int(cfg.get("n_layers_per_attn_res_block", 3))
    if d_rel < 2 or rep < 2 or chunk < 1:
        return

    with torch.no_grad():
        for li, blk in enumerate(model.layers):
            if not blk.is_sliding:
                continue

            m = li % chunk
            lo = 1 << m
            hi = min(1 << (m + 1), int(blk.rel_proj.weight.shape[0]))
            if lo >= hi:
                continue

            # 1. Equipartition-norm dyadic causal contrast in column 0 of rel_proj.weight
            p_param = blk.rel_proj.weight
            w = p_param.double().clone()
            rad_p = torch.linalg.matrix_norm(w)
            col0 = torch.zeros(w.shape[0], dtype=torch.float64, device=w.device)
            col0[lo:hi] = 1.0 / math.sqrt(float(hi - lo))
            col0[0:lo] = -1.0 / math.sqrt(float(lo))
            target_col_norm = rad_p / math.sqrt(float(d_rel))
            col0 = col0 * (target_col_norm / torch.linalg.vector_norm(col0).clamp_min(1e-12))
            w[:, 0] = col0
            rem_norm = torch.linalg.matrix_norm(w[:, 1:]).clamp_min(1e-12)
            rem_target = (rad_p.square() - target_col_norm.square()).clamp_min(0.0).sqrt()
            w[:, 1:] = w[:, 1:] * (rem_target / rem_norm)
            w = w * (rad_p / torch.linalg.matrix_norm(w).clamp_min(1e-12))
            p_param.copy_(w.to(p_param.dtype))

            # 2. Antithetic GQA sibling pooling on mode 0 of rel_linear.weight (exact 1.000x Frobenius norm)
            r_param = blk.rel_linear.weight
            wrel = r_param.double().clone()
            rad_r = torch.linalg.matrix_norm(wrel)
            wrel_v = wrel.view(kv_heads, rep, d_rel, -1)
            group_e0 = wrel_v[:, :, 0, :].square().sum(dim=(1, 2))
            diff = wrel_v[:, 0, 0, :] - wrel_v[:, 1, 0, :]
            u_g = diff / torch.linalg.vector_norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
            amp = (0.5 * group_e0).sqrt().unsqueeze(-1)
            wrel_v[:, :, 0, :] = 0.0
            wrel_v[:, 0, 0, :] = amp * u_g
            wrel_v[:, 1, 0, :] = -amp * u_g
            wrel_flat = wrel_v.reshape_as(wrel)
            wrel_flat = wrel_flat * (rad_r / torch.linalg.matrix_norm(wrel_flat).clamp_min(1e-12))
            r_param.copy_(wrel_flat.to(r_param.dtype))
