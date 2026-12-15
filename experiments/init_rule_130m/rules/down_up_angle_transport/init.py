def init_weights(model, cfg, seed):
    # Keep a constant alignment angle, not a constant residual gain:
    # the coherent term grows with the square root of the expansion.
    for layer in model.layers:
        up = layer.up_proj.weight
        down = layer.down_proj.weight
        radius = down.double().norm()
        down.add_(up.T * (radius / up.double().norm()))
        down.mul_(radius / down.double().norm())
