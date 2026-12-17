"""MLP output matrix of the sliding layers 32 times larger; full-attention layers unchanged."""


def init_weights(model, cfg, seed):
    kinds = cfg["kinds"]
    for i, layer in enumerate(model.layers):
        if kinds[i] == "sliding":
            layer.down_proj.weight.mul_(32.0)
