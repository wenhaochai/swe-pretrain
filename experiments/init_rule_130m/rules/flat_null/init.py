"""Flatten the nullgate cosine distribution at the parent's achieved radius."""
import math
import torch


def correlations(a, initial):
    chol = torch.linalg.cholesky(a @ a.T)

    def project(x):
        return x - a.T @ torch.cholesky_solve(a @ x, chol)

    c = initial.sign()
    target = math.sqrt(c.numel() / 2)
    for _ in range(24):
        c = project(c)
        c = c * (target / c.norm().clamp_min(1e-8))
        if c.abs().max() <= 1:
            break
        c.clamp_(-0.9, 0.9)
    c = project(c)
    c = c / c.abs().max().clamp_min(1)
    radius = c.norm()
    best = c
    polarity = c.sign()
    # Minimize the fourth moment on the null sphere. Penalize box violations.
    for _ in range(64):
        delta = c.pow(3) + 6 * (c - c.clamp(-0.94, 0.94))
        delta += 6 * polarity * ((c * polarity) - 0.05).clamp_max(0)
        c = project(c - 0.12 * delta)
        c = c * (radius / c.norm().clamp_min(1e-8))
        if c.abs().max() <= 1 and c.square().var() < best.square().var():
            best = c
    # Project the clipped tail back into the feasible set.
    for _ in range(48):
        c = project(polarity * (c * polarity).clamp(0.03, 0.98))
        c = c * (radius / c.norm().clamp_min(1e-8))
        if c.abs().max() <= 1:
            if c.square().var() < best.square().var():
                best = c
            break
    return best


def init_weights(model, cfg, seed):
    for block in model.layers:
        gate = block.gate_proj.weight
        up = block.up_proj.weight
        ng = gate.norm(dim=1, keepdim=True)
        nu = up.norm(dim=1, keepdim=True)
        u = up / nu
        dot = (gate * u).sum(dim=1, keepdim=True)
        c = correlations(block.down_proj.weight * (ng * nu).T, dot)
        perp = gate - dot * u
        perp = perp / perp.norm(dim=1, keepdim=True)
        gate.copy_(ng * (u * c + perp * (1 - c.square()).sqrt()))
