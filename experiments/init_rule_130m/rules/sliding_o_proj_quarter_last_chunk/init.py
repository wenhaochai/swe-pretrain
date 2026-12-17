import torch


@torch.no_grad()
def init_weights(model, cfg, seed):
    """Scale sliding o_proj radii to nominal MLP parity in the final attention chunk."""
    del seed
    block_len = int(cfg["n_layers_per_attn_res_block"])
    last_start = int(cfg["layers"]) - block_len
    roles = cfg["roles"]
    parity = float(cfg["mlp_out_scale_init"]) / float(cfg["attn_out_scale_init"])
    for name, param in model.named_parameters():
        role = roles[name]
        if (
            role["kind"] == "attn_out"
            and role["layer_kind"] == "sliding"
            and int(role["layer"]) >= last_start
        ):
            param.mul_(parity)
