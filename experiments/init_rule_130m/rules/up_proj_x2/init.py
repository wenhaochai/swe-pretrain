import math


def init_weights(model, cfg, seed):
    # Raise the value input to SwiGLU without sharpening the gate.
    factor = math.sqrt(cfg['attn_out_scale_init'] / cfg['mlp_out_scale_init'])
    for layer in model.layers:
        layer.up_proj.weight.mul_(factor)
