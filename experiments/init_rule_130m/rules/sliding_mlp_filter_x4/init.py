"""Raise only sliding MLP writes to parity via the effective temporal kernel."""


def init_weights(model, cfg, seed):
    ratio = cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init']
    for layer in model.layers:
        if layer.is_sliding:
            taps = layer.post_mlp_sconv
            # static_sconv adds the current input outside the learned filter.
            taps.mul_(ratio)
            taps[0].add_(ratio - 1)
