"""Ratio test: the sliding layers' attention and MLP writes are both 4 times quieter, so their ratio is the reference's 4 to 1.
post_attn_scale as in sap (0.5), down_proj of the same layers times 1/4 (pinned). No random numbers.
"""


def init_weights(model, cfg, seed):
    del seed
    attn, mlp = float(cfg["attn_out_scale_init"]), float(cfg["mlp_out_scale_init"])
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(mlp)
            layer.down_proj.weight.mul_(mlp / attn)
