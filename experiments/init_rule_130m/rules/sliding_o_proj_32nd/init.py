"""Pinned sub-parity sliding write (effective scale 0.0625) without speeding up post_attn_scale."""


def init_weights(model, cfg, seed):
    del seed
    ratio = (cfg["mlp_out_scale_init"] / cfg["attn_out_scale_init"]) ** 2.5
    for layer in model.layers:
        if layer.is_sliding:
            layer.o_proj.weight.mul_(ratio)
