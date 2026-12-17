"""Scale sliding attention output weights to branch parity inside mixed full-attention chunks."""


def init_weights(model, cfg, seed):
    del seed
    block_len = int(cfg["n_layers_per_attn_res_block"])
    kinds = cfg["kinds"]
    scale = float(cfg["mlp_out_scale_init"]) / float(cfg["attn_out_scale_init"])
    for idx, layer in enumerate(model.layers):
        if not layer.is_sliding:
            continue
        start = (idx // block_len) * block_len
        if "full" in kinds[start : start + block_len]:
            layer.o_proj.weight.mul_(scale)
