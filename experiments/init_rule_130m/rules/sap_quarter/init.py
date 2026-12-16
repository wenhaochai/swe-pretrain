"""Take one more geometric half-step past sliding attention parity."""
import math


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    target = parity * math.sqrt(parity / cfg['attn_out_scale_init'])
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(target)
