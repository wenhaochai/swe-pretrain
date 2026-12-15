"""Match one query to its shared key, then balance signs across output channels."""
import torch


def init_weights(model, cfg, seed):
    groups = cfg['kv_heads']
    repeats = cfg['heads'] // groups
    d = cfg['head_dim']

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp_min(1e-12)

    for block in model.layers:
        first = block.q_proj.weight.view(groups, repeats, d, -1)[:, 0]
        q = first.double()
        k = block.k_proj.weight.view(groups, d, -1).double()
        radius = norm(q)
        blend = q + k * (radius / norm(k))
        blend[:, 1::2].neg_()
        first.copy_(blend * (radius / norm(blend)))
