"""Realize sliding branch parity through the effective convolution taps."""


def init_weights(model, cfg, seed):
    ratio = cfg['mlp_out_scale_init'] / cfg['attn_out_scale_init']
    for name, taps in model.named_parameters():
        if name.endswith('.post_attn_sconv') and cfg['roles'][name]['layer_kind'] == 'sliding':
            # The residual of static_sconv contributes an implicit unit lag-0 tap.
            taps.mul_(ratio)
            taps[0].add_(ratio - 1)
