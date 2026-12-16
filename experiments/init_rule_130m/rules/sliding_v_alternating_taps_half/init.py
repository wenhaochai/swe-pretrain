"""Control of v_box_half: the same spread over the taps and the same norm, but alternating signs (tap sum zero)."""
import math


def init_weights(model, cfg, seed):
    for layer in model.layers:
        if layer.is_sliding:
            w = layer.v_sconv
            root = math.sqrt(w.shape[0])
            w[0].add_(1.0)
            h = w.norm(dim=0, keepdim=True) / root
            for i in range(w.shape[0]):
                w[i:i + 1].copy_(h if i % 2 == 0 else -h)
            w[0].sub_(1.0)
            layer.post_attn_scale.div_(root)
