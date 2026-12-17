"""Match the activation power of geometric-mean parity via gate radius only."""
import math

import torch


def init_weights(model, cfg, seed):
    a = cfg['mlp_gate_softcap']
    b = cfg['mlp_up_softcap']
    k = math.sqrt(cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init'])
    z = torch.linspace(-9, 9, 4097, dtype=torch.float64)
    w = torch.exp(-0.5 * z.square())
    v = 1 - 6 * math.exp(-4.5) / (math.sqrt(2 * math.pi) * math.erf(3 / math.sqrt(2)))
    x = math.sqrt(v) * z

    def power(t, cap, gated):
        y = cap * torch.tanh(t * x / cap)
        if gated:
            y = y * torch.sigmoid(t * x)
        return float(w @ y.square())

    target = power(1, a, True) * power(k, b, False) / power(1, b, False)
    lo, hi = 1.0, k * k
    for _ in range(32):
        mid = (lo + hi) / 2
        if power(mid, a, True) < target:
            lo = mid
        else:
            hi = mid
    for layer in model.layers:
        layer.gate_proj.weight.mul_((lo + hi) / 2)
