"""Test the MLP contribution of the full layer at each mixed chunk's start."""


def init_weights(model, cfg, seed):
    ratio = cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init']
    for layer in model.layers:
        if not layer.is_sliding:
            layer.down_proj.weight.mul_(ratio)
