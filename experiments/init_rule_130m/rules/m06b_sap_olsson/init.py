import parts

RECIPE = (("sap", 1.0), ("olsson", 1.0))


def init_weights(model, cfg, seed):
    parts.apply(model, cfg, seed, RECIPE)
