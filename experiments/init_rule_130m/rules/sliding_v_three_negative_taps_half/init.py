"""Sliding V: equal magnitudes, positive present and negative history."""
import math


def init_weights(model, cfg, seed):
    target = math.sqrt(cfg['attn_out_scale_init'] * cfg['mlp_out_scale_init'])
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(target)
            w = layer.v_sconv
            w[0].add_(1.0)
            amplitude = w.norm(dim=0) / math.sqrt(w.shape[0])
            w[0].copy_(amplitude).sub_(1.0)
            w[1:].copy_(-amplitude)
