"""GPT-2 residual scaling (Radford et al. 2019, section 2.3): the weights of the residual layers are scaled at
initialization by 1/sqrt(N), N = the number of residual layers. Two per block (attention and MLP), so N = 2 x layers;
the scaled weights are the two output projections, as in the public implementations."""
import math


def init_weights(model, cfg, seed):
    f = 1.0 / math.sqrt(2 * len(model.layers))
    for layer in model.layers:
        layer.o_proj.weight.mul_(f)
        layer.down_proj.weight.mul_(f)
