"""Bipolar local routing, position-neutral tail at the reference table radius."""
import math
import torch


@torch.no_grad()
def init_weights(model, cfg, seed):
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        table = layer.rel_proj.weight
        w = table.double()
        radius = w.norm()
        axis = w[1] - w[0]
        strength = min(math.log(layer.window) / math.sqrt(2), 0.5 * float(radius))
        impulse = axis * (strength / axis.norm().clamp_min(1e-12))
        # The common component preserves radius and cancels between real keys.
        # Its orientation and the bipolar axis minimize change from the draw.
        dc = w.mean(0)
        dc.mul_(((radius.square() - 2 * strength**2) / len(w)).sqrt()
                / dc.norm().clamp_min(1e-12))
        w.copy_(dc.expand_as(w))
        w[0].sub_(impulse)
        w[1].add_(impulse)
        table.copy_(w)
