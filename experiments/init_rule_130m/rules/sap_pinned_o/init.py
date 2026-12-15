"""Sliding attention parity via the pinned output matrix, not the adaptive gain."""

def init_weights(model, cfg, seed):
    ratio = cfg['mlp_out_scale_init'] / cfg['attn_out_scale_init']
    for layer in model.layers:
        if layer.is_sliding:
            layer.o_proj.weight.mul_(ratio)
