"""init-10/embed-std: reference init, except `embed.weight` drawn at std 0.5/sqrt(D) instead of 1/D.

The embedding is Adam-trained (lr 0.008 * sqrt(512/D), decoupled wd 0.04) and followed by RMSNorm (`embed_norm`), so its
init scale only sets the ratio init / Adam step. The reference 1/D (0.002 at D=512) is a quarter of one Adam step,
i.e. effectively a zero init that the first update overwrites. 0.5/sqrt(D) (0.022 at D=512) keeps that ratio at
about 2.8 at every width (the trainer's Adam lr scales as 1/sqrt(D) too). Every other tensor keeps its reference value.
"""
import math

import torch


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    D = cfg["hidden"]
    g = torch.Generator(device="cpu").manual_seed(seed + 2027)
    t = torch.empty(P["embed.weight"].shape)
    torch.nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
    P["embed.weight"].copy_(t * (0.5 / math.sqrt(D)))
