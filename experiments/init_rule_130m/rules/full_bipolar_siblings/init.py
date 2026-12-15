"""Opposite key matches on two full-attention siblings per KV group."""
import torch


def init_weights(model, cfg, seed):
    groups = cfg['kv_heads']
    repeats = cfg['heads'] // groups
    d = cfg['head_dim']

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp_min(1e-12)

    for block in model.layers:
        if block.is_sliding:
            continue
        queries = block.q_proj.weight.view(groups, repeats, d, -1)
        k = block.k_proj.weight.view(groups, d, -1).double()
        for sibling, sign in enumerate((1, -1)):
            q = queries[:, sibling].double()
            radius = norm(q)
            blend = q + sign * k * (radius / norm(k))
            queries[:, sibling].copy_(blend * (radius / norm(blend)))
