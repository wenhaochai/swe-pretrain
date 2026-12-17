"""Reference embed draw x 0.5*sqrt(D) (ablation control).

Same std as `embed_std_half` (0.5/sqrt(D)) but the reference draw's direction, so it is paired with the reference.
Separates scale from draw for `embed_std_half`, and scale from tie for `embed_head_symplectic`.
"""
import math


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    P["embed.weight"].mul_(0.5 * math.sqrt(cfg["hidden"]))
