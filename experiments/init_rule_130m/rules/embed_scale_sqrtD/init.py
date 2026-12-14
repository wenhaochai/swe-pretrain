"""init-10/embed-scale-1: reference embed draw rescaled to std 1/sqrt(D) (x sqrt(D) on the reference 1/D draw).

Paired with the reference draw (same direction as the reference seed's embed), so it is a pure scale change of an
Adam tensor. Scan point of init-10/embed-std (0.5/sqrt(D), own draw).
"""
import math


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    D = cfg["hidden"]
    P["embed.weight"].mul_(math.sqrt(D))
