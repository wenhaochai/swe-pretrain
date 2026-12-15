"""Open muted MLP channels through independent temporal coefficients."""
import math
import torch


def init_weights(model, cfg, seed):
    gain = math.sqrt(2) * cfg['mlp_out_scale_init']
    phase = 0
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        mask = torch.arange(layer.post_attn_scale.numel()) % 2 == phase
        phase = 1 - phase
        layer.post_attn_scale.copy_(mask * gain)
        layer.post_mlp_scale.fill_(gain)
        # Cancel the implicit direct path only on muted MLP channels.
        taps = layer.post_mlp_sconv
        taps[:, :, mask] = 0
        taps[0, :, mask] = -1
