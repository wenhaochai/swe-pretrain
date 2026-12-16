"""Compensate the sliding V moving average's coherent gain."""
import math


def init_weights(model, cfg, seed):
    for layer in model.layers:
        if layer.is_sliding:
            w = layer.v_sconv
            root = math.sqrt(w.shape[0])
            w[0].add_(1.0)
            w.copy_(w.norm(dim=0, keepdim=True) / root)
            w[0].sub_(1.0)
            layer.post_attn_scale.div_(root)
