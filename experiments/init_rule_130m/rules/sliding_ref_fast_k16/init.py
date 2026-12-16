"""Reference function at step 0, with a faster sliding attention scale: o_proj x 16 and post_attn_scale / 16 on the sliding layers.

Adam moves post_attn_scale by the same absolute step, so the effective scale (16 x post_attn_scale) can move 16 times faster.
MuonH keeps the Frobenius norm of o_proj at its init value. No random numbers.
"""

import torch


def init_weights(model, cfg, seed):
    del seed
    a_init = float(cfg["attn_out_scale_init"])  # 2.0
    k = (a_init / float(cfg["mlp_out_scale_init"])) ** 2  # 16
    with torch.no_grad():
        for blk in model.layers:
            if blk.is_sliding:
                blk.o_proj.weight.mul_(k)
                blk.post_attn_scale.fill_(a_init / k)
