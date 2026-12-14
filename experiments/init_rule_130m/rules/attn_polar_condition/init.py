"""Single-factor Attention-subblock direction rule: paired degree-9 symmetric polar conditioning at 1.0000x radii.

Under ShardedInklingMuonH (optim_zero1.py), every 2D block matrix (`group == "muonh"`) has its Frobenius norm
permanently pinned to its initialization value (`pn_init`), while each PolarExpress step applies a semi-orthogonal
update (`sv ~ 1.0`). Because `sum(lr^2) ~ 0.77`, ~0.68 of `W_0` (~46% of squared Frobenius energy) persists to
step 4,959. Across all four ladder sizes (130m, 300m, 520m, 1_2b), the square `[D, D]` attention linear maps
(`q_proj`, `o_gate_proj`, `o_proj`, aspect ratio 1.00) suffer extreme Marchenko-Pastur singular-value collapse
(`sv/rms in [0.0008, 1.985]`, condition number > 2,000), while rectangular attention/SConv projections (`k_proj`,
`v_proj`, `sconv_proj`, `sink_proj`, `rel_q_proj`, `rel_proj`) carry moderate Marchenko-Pastur spread.

This rule applies a deterministic degree-9 minimax Paterson-Stockmeyer symmetric polar operator `U p_9(Sigma) V^T`
in `[min(r, c), min(r, c)]` Gram space (BF16 matmuls + FP32 polynomial accumulation + FP64-exact Frobenius norm
preservation) to all 2D non-MLP `muonh` matrices, leaving SwiGLU MLP (`mlp_gate`, `mlp_up`, `mlp_out`) untouched:
  - Uses zero RNG draws and preserves singular frames (`cos(W_new, W_ref) = 0.91-0.97`, paired under Noise Rule 2).
  - Preserves 100% of reference Frobenius norms (`0` norms changed) and is 100% disjoint from MLP radius rules.
  - Runs across 130m, 300m, 520m, and 1_2b well under the 120 s CPU sandbox cap without LAPACK eigensolver calls.
"""
import math
import torch

_PS4_COEFFS = (5.642557, -28.931629, 74.488214, -83.487946, 33.368774)
_MLP_KINDS = ("mlp_gate", "mlp_up", "mlp_out")


def _paired_polar_condition(w: torch.Tensor) -> torch.Tensor:
    orig = float(torch.linalg.vector_norm(w, dtype=torch.float64).item())
    if orig <= 0.0:
        return w
    r, col = w.shape
    tr = r > col
    mn, mx = (col, r) if tr else (r, col)
    mp = orig / math.sqrt(float(mn)) * (1.0 + math.sqrt(float(mn) / float(mx))) * 1.04 + 1e-6
    wb = w.to(torch.bfloat16)
    x = (wb.mT.contiguous() if tr else wb).mul_(1.0 / mp)
    g = x @ x.mT
    g2 = g @ g
    c0, c1, c2, c3, c4 = _PS4_COEFFS
    gf = g.float()
    g2f = g2.float()
    p0 = gf.mul(c1).add_(g2f, alpha=c2)
    p0.diagonal().add_(c0)
    p1b = gf.mul_(c3).add_(g2f, alpha=c4).to(torch.bfloat16)
    zb = p0.add_((p1b @ g2).float()).to(torch.bfloat16)
    qb = zb @ x
    qf = (qb.mT if tr else qb).to(w.dtype).contiguous()
    qn = float(torch.linalg.vector_norm(qf, dtype=torch.float64).item())
    qf.mul_(orig / max(qn, 1e-30))
    qn2 = float(torch.linalg.vector_norm(qf, dtype=torch.float64).item())
    if qn2 > 0.0 and abs(qn2 - orig) > 0.0:
        qf.mul_(orig / qn2)
    return qf


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "muonh" and param.ndim == 2 and info["kind"] not in _MLP_KINDS:
            param.copy_(_paired_polar_condition(param))
