"""Use the dynamic key's lag-j coefficient to write the lag-(j-1) value."""


def init_weights(model, cfg, seed):
    groups = cfg['kv_heads']
    taps = cfg['sconv_kernel_size']
    for layer, kind in zip(model.layers, cfg['kinds']):
        if kind != 'full':
            continue
        k = layer.k_sconv_proj.weight.view(groups, taps, -1)
        v = layer.v_sconv_proj.weight.view(groups, taps, -1)
        radius = v.norm()
        v[:, :-1].copy_(k[:, 1:])
        v.mul_(radius / v.norm().clamp_min(1e-12))
