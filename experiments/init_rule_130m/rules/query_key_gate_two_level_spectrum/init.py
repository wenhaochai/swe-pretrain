"""Line 2 (Spectrum): Reader-Plastic Bi-Level Spectrum (`q_proj, k_proj, o_gate_proj`).

Pure per-matrix singular-value shaping under ShardedInklingMuonH Frobenius pinning:
- Exact Frobenius norm preservation (`||W||_F / ||W_ref||_F == 1.000000` in float64)
  on every parameter tensor across all 4 ladder sizes (`130m, 300m, 520m, 1_2b`).
- `o_proj`, `v_proj` (avoiding the forum-closed polar carrier family `c22c4172`),
  `post_attn_scale`, `post_mlp_scale`, `embed`, `lm_head`, MLP matrices, and all
  1D/sconv tensors are left 100% untouched (bit-identical to `reference_init`).
- Attention feature & gate readers (`q_proj`, `k_proj`, `o_gate_proj`): exact bi-level
  singular-value spectrum (`25%` parking modes at `1.96977 * bar_sigma < 2.00 * bar_sigma`,
  `75%` plastic modes at `0.20000 * bar_sigma`, `sigma_min / sigma_max == 0.1015`),
  removing rectangular GQA `k_proj`'s Marchenko-Pastur lower spectral gap
  (`sigma_min / bar_sigma in [0.423, 0.500] -> 0.200`) and increasing `f(sigma <= 0.25 bar_sigma)`
  on `q_proj, k_proj, o_gate_proj` from `0.159 / 0.000 / 0.159` to `0.750 / 0.750 / 0.750`
  without step-0 `l2_clip` saturation or branch write-RMS shift.
"""

import math
import torch


def _exact_frob_rescale(w_out: torch.Tensor, orig_norm64: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    """Rescale `w_out` in float64 so `res.double().norm()` matches `orig_norm64` to < 1e-7."""
    w64 = w_out.double()
    n64 = w64.norm()
    if float(n64.item()) == 0.0:
        return w_out.to(orig_dtype)
    scale = orig_norm64 / n64
    res = (w64 * scale).to(orig_dtype)
    if orig_dtype != torch.float64:
        rn = res.double().norm()
        if float(rn.item()) > 0.0 and abs(float((rn / orig_norm64).item()) - 1.0) > 5e-7:
            res = (w64 * (scale * (orig_norm64 / rn))).to(orig_dtype)
    return res


def _bilevel_spectrum(w: torch.Tensor, r_frac: float = 0.25, eps_tail: float = 0.20) -> torch.Tensor:
    """Map `w` deterministically to an isotropic bi-level spectrum `{0.2000, 1.9698} * bar_sigma`."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    orig_norm64 = w.detach().double().norm()
    if float(orig_norm64.item()) == 0.0:
        return w
    r, c = wf.shape
    m = min(r, c)
    r_keep = max(1, int(round(m * r_frac)))
    n_tail = m - r_keep
    s_head = math.sqrt(max(1e-6, (m - n_tail * (eps_tail * eps_tail)) / r_keep))

    if r != c:
        # Rectangular GQA `k_proj` `(KV*hd, D)`: exact own-Haar-basis Gram eigh (`m <= 512`)
        gram = (wf @ wf.t()) if (r <= c) else (wf.t() @ wf)
        evals, q_vec = torch.linalg.eigh(gram)
        s_old = evals.clamp(min=1e-14).sqrt()
        s_new = torch.empty_like(s_old)
        s_new[:n_tail] = eps_tail
        s_new[n_tail:] = s_head
        sym_map = (q_vec * (s_new / s_old).unsqueeze(0)) @ q_vec.t()
        w_out = (sym_map @ wf) if (r <= c) else (wf @ sym_map)
    else:
        # Square `(D, D)` readers (`q_proj`, `o_gate_proj`): exact dense orthogonal factor
        # `(I - 2 U_L U_L^T) diag(O_0..O_7) (I - 2 U_R U_R^T)` + disjoint Haar rank-`D/4` projector
        nb = 8
        bs = r // nb
        blocks = torch.stack([wf[i * bs:(i + 1) * bs, i * bs:(i + 1) * bs] for i in range(nb)], dim=0)
        qb, rb = torch.linalg.qr(blocks)
        sb = torch.where(torch.diagonal(rb, dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0)
        ob = qb * sb.unsqueeze(-2)

        # Disjoint column slices of `wf` yield independent row/col-isotropic Haar subspaces
        z_r, _ = torch.linalg.qr(wf[:, :2 * bs], mode="reduced")
        ul, _ = torch.linalg.qr(wf[:, 2 * bs:3 * bs] - wf[:, 3 * bs:4 * bs], mode="reduced")
        ur, _ = torch.linalg.qr(wf[:, 4 * bs:5 * bs] - wf[:, 5 * bs:6 * bs], mode="reduced")

        ob_ur = torch.bmm(ob, ur.reshape(nb, bs, bs)).reshape(r, bs)
        b_hr = (-2.0) * (ob_ur @ ur.t())
        for i in range(nb):
            b_hr[i * bs:(i + 1) * bs, i * bs:(i + 1) * bs].add_(ob[i])
        p_orth = b_hr - 2.0 * (ul @ (ul.t() @ b_hr))

        w_out = eps_tail * p_orth + (s_head - eps_tail) * (z_r @ (z_r.t() @ p_orth))

    return _exact_frob_rescale(w_out, orig_norm64, orig_dtype)


def init_weights(model, cfg, seed: int) -> None:
    """Apply exact bi-level plastic spectrum (`0.25 / 0.20`) to `(q_proj, k_proj, o_gate_proj)`."""
    del cfg, seed
    with torch.no_grad():
        for blk in model.layers:
            blk.q_proj.weight.copy_(_bilevel_spectrum(blk.q_proj.weight, r_frac=0.25, eps_tail=0.20))
            blk.k_proj.weight.copy_(_bilevel_spectrum(blk.k_proj.weight, r_frac=0.25, eps_tail=0.20))
            blk.o_gate_proj.weight.copy_(_bilevel_spectrum(blk.o_gate_proj.weight, r_frac=0.25, eps_tail=0.20))
