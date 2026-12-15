"""Sliding attention parity with faster static-key learning in full attention."""


def init_weights(model, cfg, seed):
    for layer in model.layers:
        if layer.is_sliding:
            layer.post_attn_scale.fill_(cfg['mlp_out_scale_init'])
        else:
            # K = (I + static + dynamic) * projected_key / 3.
            # Rescale the whole kernel, including the implicit identity.
            layer.k_proj.weight.mul_(4)
            layer.k_sconv_proj.weight.mul_(0.25)
            layer.k_sconv_static.mul_(0.25)
            layer.k_sconv_static[0].sub_(0.75)
