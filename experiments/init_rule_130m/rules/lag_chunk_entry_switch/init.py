"""At sliding chunk entries, expose a second signed local lag choice."""
import math


def init_weights(model, cfg, seed):
    chunk = cfg['n_layers_per_attn_res_block']
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        table = layer.rel_proj.weight
        w = table.double()
        radius = w.norm()
        strength = min(math.log(layer.window) / math.sqrt(2), float(radius) / 3)
        axis = w[1] - w[0]
        first = axis / axis.norm().clamp_min(1e-12)
        impulse = axis * (strength / axis.norm().clamp_min(1e-12))
        w[0] = -impulse
        w[1] = impulse
        n = 2
        if layer.layer_idx % chunk == 0:
            second = w[3] - w[2]
            second = second - second.dot(first) * first
            other = second * (strength / second.norm().clamp_min(1e-12))
            w[2] = -other
            w[3] = other
            n = 4
        remaining = radius.square() - n * strength ** 2
        w[n:].mul_(remaining.sqrt() / w[n:].norm().clamp_min(1e-12))
        table.copy_(w)
