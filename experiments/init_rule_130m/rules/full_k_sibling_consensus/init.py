"""Distribute full-attention self-match across GQA siblings via the shared key."""


def init_weights(model, cfg, seed):
    for block in model.layers:
        if block.is_sliding:
            continue
        k = block.k_proj.weight.view(block.KV, block.hd, cfg['hidden'])
        q = block.q_proj.weight.view(block.KV, -1, block.hd, cfg['hidden'])
        consensus = q.sum(dim=1)
        radius = k.norm(dim=(1, 2), keepdim=True)
        mixed = k + consensus * (radius / consensus.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12))
        k.copy_(mixed * (radius / mixed.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)))
