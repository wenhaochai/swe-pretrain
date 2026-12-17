"""Sliding attention almost muted for the whole run: o_proj of the sliding layers is 1024 times smaller (pinned). No random numbers."""


def init_weights(model, cfg, seed):
    del seed
    ratio = (float(cfg["mlp_out_scale_init"]) / float(cfg["attn_out_scale_init"])) ** 5
    for layer in model.layers:
        if layer.is_sliding:
            layer.o_proj.weight.mul_(ratio)
