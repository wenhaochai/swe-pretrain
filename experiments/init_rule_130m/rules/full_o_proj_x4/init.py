"""Pin full-attention output matrices 4x louder (attn_out_scale_init / mlp_out_scale_init) to lift global header share in odd BlockAttnRes chunks."""


def init_weights(model, cfg, seed):
    factor = cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init']
    for layer in model.layers:
        if not layer.is_sliding:
            layer.o_proj.weight.mul_(factor)
