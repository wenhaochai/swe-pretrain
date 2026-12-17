import torch


@torch.no_grad()
def init_weights(model, cfg, seed):
    """Pin late-half pure-sliding BlockAttnRes chunks' o_proj radii to 1:1 nominal MLP parity (layers 6..8 at 300m)."""
    del seed
    block_len = int(cfg["n_layers_per_attn_res_block"])
    kinds = cfg["kinds"]
    half_depth = len(kinds) // 2
    parity_scale = float(cfg["mlp_out_scale_init"]) / float(cfg["attn_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        role = roles[name]
        if role["kind"] == "attn_out" and role["layer_kind"] == "sliding":
            start = (int(role["layer"]) // block_len) * block_len
            if start >= half_depth and "full" not in kinds[start : start + block_len]:
                param.mul_(parity_scale)
