"""Quiet MLP: down_proj of every layer is 8 times smaller (pinned), so the effective MLP write scale is 0.0625. Attention is the reference. No random numbers.
"""


def init_weights(model, cfg, seed):
    del seed
    ratio = (float(cfg["mlp_out_scale_init"]) / float(cfg["attn_out_scale_init"])) ** 1.5
    for layer in model.layers:
        layer.down_proj.weight.mul_(ratio)
