"""SAP parent with only the sliding SwiGLU gate radius reduced."""


def init_weights(model, cfg, seed):
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(cfg['mlp_out_scale_init'])
            layer.gate_proj.weight.mul_(1 / 8)
