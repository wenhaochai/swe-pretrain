def init_weights(model, cfg, seed):
    # Match the residual function of post_mlp_scale parity without
    # reducing the relative Adam step of the per-channel scale.
    factor = cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init']
    for layer in model.layers:
        layer.down_proj.weight.mul_(factor)
