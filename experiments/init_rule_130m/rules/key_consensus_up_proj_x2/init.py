"""Full key consensus and pinned SwiGLU value amplitude."""
import math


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
    # Raise the value input to SwiGLU without sharpening the gate.
    factor = math.sqrt(cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init'])
    for layer in model.layers:
        layer.up_proj.weight.mul_(factor)
