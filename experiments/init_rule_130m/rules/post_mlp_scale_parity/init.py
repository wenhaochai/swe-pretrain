"""Sublayer-scale parity: `post_mlp_scale` = `attn_out_scale_init`.

In Inkling 2 (`model.py:162-164, 1004-1007, 1185-1202`), `sublayer_scale = True`
initializes `post_attn_scale` to `attn_out_scale_init` (`2.0`) and `post_mlp_scale`
to `mlp_out_scale_init` (`0.5`), creating a 4:1 attention-to-MLP residual scale
asymmetry. Because SwiGLU (`softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)`)
already attenuates unit-variance MLP activations to `RMS ~ 0.595`, multiplying by
`post_mlp_scale = 0.5` starves step-0 MLP residual updates to `RMS ~ 0.298` (`6.7x`
below `attn_out_scale_init = 2.0`), especially at `BlockAttnRes` chunk boundaries
(`pos == 0`, where `block_residual` resets to `a_f32 + m_f32`).

Setting every `post_mlp_scale` Adam scalar (`roles[name]["ref_init"] == "mlp_out_scale_init"`)
to `float(cfg["attn_out_scale_init"])` restores 1:1 sublayer-scale parity across all
four ladder sizes (`130m`, `300m`, `520m`, `1_2b`) with zero numeric literals, zero
RNG draws, and zero change to any MuonH-pinned 2D matrix radius or effective step size.
"""


def init_weights(model, cfg, seed):
    del seed
    if not cfg.get("sublayer_scale"):
        return
    target = float(cfg["attn_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] == "mlp_out_scale_init":
            param.fill_(target)
