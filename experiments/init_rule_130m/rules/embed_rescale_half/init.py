"""init-10/embed-rescale-05 (ablation control, not a ranked candidate): reference embed draw x 0.5*sqrt(D).

Same std as init-10/embed-std (0.5/sqrt(D)) but the reference draw's direction, so it is paired with the reference.
Separates scale from draw for embed-std, and scale from tie for init-01/exp02-embed-head-symplectic.
"""
import math


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    P["embed.weight"].mul_(0.5 * math.sqrt(cfg["hidden"]))
