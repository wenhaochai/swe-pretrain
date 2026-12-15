"""Sliding attention parity with faster relative MLP input gain learning."""


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    ratio = cfg['attn_out_scale_init'] / parity
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(parity)
            # Preserve both preactivations while reducing Adam's gain denominator.
            layer.post_attention_layernorm.div_(ratio)
            layer.gate_proj.weight.mul_(ratio)
            layer.up_proj.weight.mul_(ratio)
