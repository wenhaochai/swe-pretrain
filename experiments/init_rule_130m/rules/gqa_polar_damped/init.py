"""Paired Tikhonov-Damped GQA-Subspace Symmetric Polar Initialization for MuonH.

Applies deterministic, norm-preserving, Tikhonov-damped GQA-subspace symmetric polar
orthogonalization to every 2D matrix optimized by MuonH (all 2D parameters excluding
token embeddings and tied/untied lm_head, across both main transformer blocks and
MTP blocks). All reference radii, 1D norms/gates, embeddings, and lm_head remain at
their exact reference values, consuming zero new random numbers.
"""

import torch

_RIDGE = 5e-3
_EPS = 1e-12


def _is_muonh_2d(name: str, param: torch.Tensor) -> bool:
    if param.ndim != 2:
        return False
    low = name.lower()
    return ("embed" not in low) and ("lm_head" not in low)


def _fast_frob_norm(x: torch.Tensor) -> float:
    return float(x.norm(dim=-1).double().norm().item())


def _eigh_inv_sqrt(gram: torch.Tensor, ridge_eye: torch.Tensor) -> torch.Tensor:
    mat = gram + ridge_eye
    try:
        ev, u = torch.linalg.eigh(mat)
    except RuntimeError:
        ev64, u64 = torch.linalg.eigh(mat.double())
        ev, u = ev64.float(), u64.float()
    return torch.bmm(u * ev.clamp(min=_EPS).rsqrt().unsqueeze(-2), u.mT)


def _gqa_polar_project_(
    param: torch.Tensor,
    kv_heads: int,
    head_dim: int,
    eye_cache: dict,
    ridge: float = _RIDGE,
) -> None:
    r, c = param.shape
    tr = r > c
    m, n = (c, r) if tr else (r, c)

    ref_norm = _fast_frob_norm(param)
    if ref_norm <= _EPS:
        return

    if m < 2 * head_dim:
        xd = (param.t() if tr else param).float()
        gram = torch.mm(xd, xd.t()).unsqueeze(0)
        diag_mean = float(gram.diagonal(dim1=-2, dim2=-1).mean().item())
        eye1 = eye_cache.get(m)
        if eye1 is None:
            eye1 = torch.eye(m, dtype=torch.float32, device=param.device)
            eye_cache[m] = eye1
        inv_sqrt = _eigh_inv_sqrt(gram, (diag_mean * ridge + _EPS) * eye1).squeeze(0)
        yd = torch.mm(inv_sqrt, xd)
        param.copy_(yd.t() if tr else yd)
    else:
        wb = param.to(dtype=torch.bfloat16)
        xb = wb.t().contiguous() if tr else wb.contiguous()

        use_gqa = (kv_heads > 1) and (m % kv_heads == 0) and ((m // kv_heads) >= 2 * head_dim)
        k = kv_heads if use_gqa else 1
        b = m // k

        eye = eye_cache.get(b)
        if eye is None:
            eye = torch.eye(b, dtype=torch.float32, device=param.device)
            eye_cache[b] = eye

        blks = xb.view(k, b, n)
        gram = torch.bmm(blks, blks.mT).float()
        diag_mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        inv_sqrt = _eigh_inv_sqrt(gram, (diag_mean * ridge + _EPS) * eye).to(dtype=torch.bfloat16)
        yb = torch.bmm(inv_sqrt, blks).view(m, n)
        param.copy_(yb.t() if tr else yb)

    cur_norm = _fast_frob_norm(param)
    if cur_norm > _EPS:
        param.mul_(ref_norm / cur_norm)
        post_norm = _fast_frob_norm(param)
        if post_norm > _EPS and abs(post_norm - ref_norm) > 1e-7 * ref_norm:
            param.mul_(ref_norm / post_norm)


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed  # Pure deterministic paired transform of the reference seed draw.
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    eye_cache = {}

    with torch.no_grad():
        for name, param in model.named_parameters():
            if _is_muonh_2d(name, param):
                _gqa_polar_project_(
                    param,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    eye_cache=eye_cache,
                )
