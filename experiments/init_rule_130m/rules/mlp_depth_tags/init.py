"""Tag nonlexical depth states using the mean of a weakly correlated SwiGLU."""
import math
import torch


def init_weights(model, cfg, seed):
    d, width = cfg['hidden'], cfg['inter']
    marker = torch.ones(d)
    marker[1::2] = -1
    marker.div_(math.sqrt(d))
    ratio = 0.5 * cfg['mlp_out_scale_init'] / cfg['attn_out_scale_init']
    strength = ratio * math.sqrt(d / width)
    query = -math.log(2) / ratio * marker
    for block in model.layers:
        gate = block.gate_proj.weight
        up = block.up_proj.weight
        signs = (marker @ block.down_proj.weight).sign()
        radius = up.norm()
        up.addcmul_(gate, signs[:, None], value=strength)
        up.mul_(radius / up.norm())
        if block.attn_res_query is not None:
            block.attn_res_query.copy_(query.expand_as(block.attn_res_query))
