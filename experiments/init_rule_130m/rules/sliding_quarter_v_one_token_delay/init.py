"""Sliding attention at parity with the MLP (post_attn_scale 0.5), and the value filter of the sliding layers starts as a
pure delay of one token, (0, 1, 0, 0), keeping each channel's filter norm."""


def init_weights(model, cfg, seed):
    del seed
    for layer in model.layers:
        if layer.is_sliding:
            w = layer.v_sconv
            w[0].add_(1.0)
            norm = w.norm(dim=0)
            w.zero_()
            w[1].copy_(norm)
            w[0].sub_(1.0)
            layer.post_attn_scale.fill_(cfg["mlp_out_scale_init"])
