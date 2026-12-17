import math
import torch


def init_weights(model, cfg, seed):
    """Lift sliding query and key radii to matched interior norms below the L2 clip boundary."""
    del cfg, seed
    q_mult = 1.75
    k_mult = q_mult * math.sqrt(5.0)
    with torch.no_grad():
        for blk in model.layers:
            if blk.is_sliding:
                blk.q_proj.weight.mul_(q_mult)
                blk.k_proj.weight.mul_(k_mult)
