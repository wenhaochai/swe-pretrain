"""Bound the second exponential moment of the full-attention dynamic-key null."""
import math


def init_weights(model, cfg, seed):
    c = cfg['model_config']
    length_gain = 1 + c['log_scaling_alpha'] * math.log(
        max(1, c['seq_len'] / c['log_scaling_n_floor'])
    )
    # The dynamic 4-tap convolution returns (x + dyn(x)) / 3.
    # Keep the second-moment argument 2 * gain * length_gain / 3
    # halfway to the product-normal singularity at 1.
    gain = 3 / (4 * length_gain)
    for i, kind in enumerate(cfg['kinds']):
        if kind == 'full':
            model.layers[i].q_scale.fill_(gain)
