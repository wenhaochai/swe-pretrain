"""Sliding parity with accelerated gain updates in full-attention chunks."""


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    ratio = parity / cfg['attn_out_scale_init']
    chunk = cfg['n_layers_per_attn_res_block']
    for start in range(0, cfg['layers'], chunk):
        layers = model.layers[start:start + chunk]
        rate = ratio if any(not layer.is_sliding for layer in layers) else 1.0
        for layer in layers:
            scale = parity if layer.is_sliding else cfg['attn_out_scale_init']
            layer.post_attn_scale.fill_(scale * rate)
            layer.post_mlp_scale.fill_(parity * rate)
