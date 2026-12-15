"""One reciprocal rescaling from sliding attention parity."""


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    factor = cfg['attn_out_scale_init'] / parity
    for layer in model.layers:
        if layer.is_sliding:
            layer.o_proj.weight.mul_(factor)
            layer.post_attn_scale.fill_(parity / factor)
