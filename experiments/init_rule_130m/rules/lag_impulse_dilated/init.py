import math


def init_weights(model, cfg, seed):
    # Bipolar local impulse: one sign of a head's relative state selects
    # the designated past token, the other the current token. Keep the table radius.
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        table = layer.rel_proj.weight
        w = table.double()
        radius = w.norm()
        axis = w[1] - w[0]
        # Target log(window) at sqrt(2) standard deviations.
        strength = min(math.log(layer.window) / math.sqrt(2), 0.5 * float(radius))
        impulse = axis * (strength / axis.norm().clamp_min(1e-12))
        w[0] = -impulse
        w[1] = impulse
        w[2:].mul_((radius.square() - 2 * strength ** 2).sqrt() / w[2:].norm().clamp_min(1e-12))
        table.copy_(w)

        # Replace repeated lag-one reads with a binary receptive field.
        chunk = cfg["model_config"]["n_layers_per_attn_res_block"]
        lag = 2 ** (layer.layer_idx % chunk)
        if lag != 1:
            table[[1, lag]] = table[[lag, 1]]
