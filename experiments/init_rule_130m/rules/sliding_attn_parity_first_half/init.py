"""Location test: post_attn_scale starts at mlp_out_scale_init instead of attn_out_scale_init in the first half of the sliding layers only.
Everything else is the reference. No random numbers.
"""


def init_weights(model, cfg, seed):
    del seed
    order = [layer for layer in model.layers if layer.is_sliding]
    for layer in order[:len(order) // 2]:
        layer.post_attn_scale.fill_(float(cfg["mlp_out_scale_init"]))
