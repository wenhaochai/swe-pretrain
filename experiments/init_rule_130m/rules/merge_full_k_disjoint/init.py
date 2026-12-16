"""Full key consensus and alternating disjoint sliding writes."""
import math
import torch


def disjoint(model, cfg):
    gain = math.sqrt(2) * cfg['mlp_out_scale_init']
    phase = 0
    for block in model.layers:
        if block.is_sliding:
            mask = torch.arange(block.post_attn_scale.numel()) % 2 == phase
            block.post_attn_scale.copy_(mask * gain)
            block.post_mlp_scale.copy_((~mask) * gain)
            phase = 1 - phase


def centroid(model, cfg):
    for block in model.layers:
        if block.is_sliding:
            continue
        k = block.k_proj.weight.view(block.KV, block.hd, cfg['hidden'])
        q = block.q_proj.weight.view(block.KV, -1, block.hd, cfg['hidden'])
        consensus = q.sum(dim=1)
        radius = k.norm(dim=(1, 2), keepdim=True)
        mixed = k + consensus * (radius / consensus.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12))
        k.copy_(mixed * (radius / mixed.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)))


def init_weights(model, cfg, seed):
    disjoint(model, cfg)
    centroid(model, cfg)
