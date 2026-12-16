"""Host test (300m ladder): the reference embed draw times 0.25*sqrt(512) = 5.657, at every width.

Half the 130m multiplier. With embed_ratio130 and embed-rescale-05 it brackets the 300m embed-scale optimum.
"""
import math


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    P["embed.weight"].mul_(0.25 * math.sqrt(512))
