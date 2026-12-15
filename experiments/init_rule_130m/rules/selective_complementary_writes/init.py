"""Route low common-mode attention rows to the residual, other channels to MLP."""
import math


def init_weights(model, cfg, seed):
    gain = math.sqrt(2) * cfg['mlp_out_scale_init']
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        # A value component constant over positions is repeated across sibling heads.
        # Compare row energy on this subspace with total row energy.
        weight = layer.o_proj.weight
        groups = weight.reshape(weight.size(0), layer.KV, layer.H // layer.KV, layer.hd)
        common = groups.mean(2).square().sum((1, 2)) * groups.size(2)
        frac = common / weight.square().sum(1).clamp_min(1e-12)
        active = frac.argsort()[:frac.numel() // 2]
        layer.post_attn_scale.zero_()
        layer.post_attn_scale[active] = gain
        layer.post_mlp_scale.fill_(gain)
        layer.post_mlp_scale[active] = 0
