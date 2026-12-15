"""Disjoint sliding attention and MLP writes at equal RMS gain."""
import math
import torch


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    phase = 0
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        attn = layer.post_attn_scale
        mlp = layer.post_mlp_scale
        channel = torch.arange(attn.numel())
        mask = (channel % 2 == phase)
        attn.copy_(mask * (math.sqrt(2) * parity))
        mlp.copy_((~mask) * (math.sqrt(2) * parity))
        phase = 1 - phase
