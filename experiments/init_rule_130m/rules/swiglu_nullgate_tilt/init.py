"""Tilt SwiGLU gates while cancelling the leading constant MLP write."""
import math
import torch


def _correlations(down, strength, initial):
    # Under isotropic inputs, the quadratic term has mean proportional to
    # ||gate_i|| ||up_i|| cos_i. Project this write to zero in output space.
    a = down * strength
    chol = torch.linalg.cholesky(a @ a.T)
    c = initial.sign()
    # Alternate null projection and clipping, aiming at RMS cosine 1/sqrt(2).
    target = math.sqrt(c.numel() / 2)
    for _ in range(24):
        c = c - a.T @ torch.cholesky_solve(a @ c, chol)
        c = c * (target / c.norm().clamp_min(1e-8))
        if c.abs().max() <= 1:
            break
        c.clamp_(-0.9, 0.9)
    c = c - a.T @ torch.cholesky_solve(a @ c, chol)
    return c / c.abs().max().clamp_min(1)


def init_weights(model, cfg, seed):
    params = dict(model.named_parameters())
    for name, gate in params.items():
        if cfg['roles'][name]['kind'] != 'mlp_gate':
            continue
        prefix = name.rsplit('gate_proj.weight', 1)[0]
        up = params[prefix + 'up_proj.weight']
        down = params[prefix + 'down_proj.weight']
        ng = gate.norm(dim=1, keepdim=True)
        nu = up.norm(dim=1, keepdim=True)
        u = up / nu
        dot = (gate * u).sum(dim=1, keepdim=True)
        c = _correlations(down, (ng * nu).T, dot)
        perp = gate - dot * u
        perp = perp / perp.norm(dim=1, keepdim=True)
        gate.copy_(ng * (u * c + perp * (1 - c.square()).sqrt()))
