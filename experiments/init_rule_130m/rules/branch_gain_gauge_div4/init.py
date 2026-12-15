def init_weights(model, cfg, seed):
    """Sublayer-gain gauge: divide every post_attn_scale and post_mlp_scale by attn_out_scale_init / mlp_out_scale_init.

    Both branch gains of every layer shrink by the same factor (4 in all four sizes: 2.0 -> 0.5 and 0.5 -> 0.125), so
    the 4:1 attention:MLP ratio and, through BlockAttnRes normalisation, the step-0 forward stay at the reference. What
    changes is the gain level: Adam takes steps of the same absolute size, so each gain moves 4x faster relative to its
    value. This isolates the gain-LR gauge that separates sliding post_attn parity (gains 0.5, 0.14225 at 300m) from
    its forward twin post_mlp parity (gains 2.0, 0.14394; init-26 #2308d29: final-hidden delta cos 0.95).
    """
    del seed
    if not cfg.get("sublayer_scale"):
        return
    ratio = float(cfg["attn_out_scale_init"]) / float(cfg["mlp_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] in (
                "attn_out_scale_init", "mlp_out_scale_init"):
            param.div_(ratio)
