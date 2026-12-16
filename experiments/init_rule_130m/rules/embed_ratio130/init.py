"""Host test (300m ladder): the reference embed draw times the 130m multiplier 0.5*sqrt(512) = 11.314, at every width.

At 130m it equals embed_rescale_half. At 300m it keeps the 130m ratio of the embed norm to the reference
(11.3x) instead of 0.5*sqrt(768) = 13.9x. Tests whether the 300m loss of embed_rescale_half is an overshoot of that ratio.
"""
import math


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    P["embed.weight"].mul_(0.5 * math.sqrt(512))
