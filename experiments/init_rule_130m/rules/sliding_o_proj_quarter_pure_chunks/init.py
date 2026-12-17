import torch


@torch.no_grad()
def init_weights(model, cfg, seed):
    """Pin pure-sliding BlockAttnRes chunks' o_proj radii to 0.25x (1:1 nominal MLP parity)."""
    del seed
    block_len = int(cfg["n_layers_per_attn_res_block"])
    kinds = cfg["kinds"]
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        role = roles[name]
        if role["kind"] == "attn_out" and role["layer_kind"] == "sliding":
            start = (int(role["layer"]) // block_len) * block_len
            if "full" not in kinds[start : start + block_len]:
                # 0.25 brings pure-sliding-chunk attention write to 1:1 nominal MLP parity.
                param.mul_(0.25)
