"""Preserve sliding parity while speeding MLP temporal kernel learning."""


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    ratio = cfg['attn_out_scale_init'] / parity
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        layer.post_attn_scale.fill_(parity)
        layer.down_proj.weight.mul_(ratio)
        # static_sconv adds the current input to the learned lag-zero tap.
        taps = layer.post_mlp_sconv
        taps.div_(ratio)
        taps[0].add_(1 / ratio - 1)
