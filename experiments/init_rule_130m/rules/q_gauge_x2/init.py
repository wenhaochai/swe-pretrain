"""Keep the initial scaled query fixed; double q_scale's relative Adam step."""


def init_weights(model, cfg, seed):
    for layer in model.layers:
        layer.q_proj.weight.mul_(2.0)
        layer.q_scale.mul_(0.5)
