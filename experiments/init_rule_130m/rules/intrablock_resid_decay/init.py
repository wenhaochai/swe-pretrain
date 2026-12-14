"""Intra-block residual variance equalization for Block-AttnRes (`init-03/exp02-intrablock-decay`).

In Inkling 2 (`Block.forward`), `block_residual` resets at every `BlockAttnRes` boundary
(`pos = layer % n_layers_per_attn_res_block == 0`) and accumulates unnormalized attention + MLP
updates across `pos = 0, 1, ..., B - 1` before `unweighted_rms_norm_f32` compresses the chunk
into `normed_blocks` (or passes the final chunk into `final_h`). Across all four ladder sizes
(`130m`, `300m`, `520m`, `1_2b`), `full_attn_offset = 3`, `full_attn_every = 6`, and `B = 3`
place 100% of full-attention retrieval layers at `pos == 0`, where equal pinned radii `[1, 1, 1]`
dilute `pos == 0` roughly 3:1 to 4:1 in variance beneath `pos = 1, 2` sliding-window layers.

Scaling both `o_proj.weight` (`kind == "attn_out"`) and `down_proj.weight` (`kind == "mlp_out"`)
by `1 / sqrt(1 + pos)` preserves the within-layer `attn:mlp` ratio while restoring balanced
intra-block residual variance across `pos = 0 .. B - 1`.
"""

import math


def init_weights(model, cfg, seed):
    block_size = int(cfg["model_config"]["n_layers_per_attn_res_block"])
    if block_size <= 1:
        return
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["kind"] in ("attn_out", "mlp_out"):
            pos = int(info["layer"]) % block_size
            if pos > 0:
                param.mul_(1.0 / math.sqrt(1.0 + float(pos)))
