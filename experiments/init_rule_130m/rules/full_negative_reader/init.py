"""Isolate the negative full-attention query reader of full-bipolar."""
import torch


def init_weights(model, cfg, seed):
    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp_min(1e-12)

    for block in model.layers:
        if block.is_sliding or block.H < 2 * block.KV:
            continue
        queries = block.q_proj.weight.view(block.KV, -1, block.hd, cfg['hidden'])
        k = block.k_proj.weight.view_as(queries[:, 1]).double()
        q = queries[:, 1].double()
        radius = norm(q)
        blend = q - k * (radius / norm(k))
        queries[:, 1].copy_(blend * (radius / norm(blend)))
