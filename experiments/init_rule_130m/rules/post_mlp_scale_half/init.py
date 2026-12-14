"""Half-strength sublayer-scale parity (`init-25/pms-half`), a single-rule ablation of job 40.

Job 40 (`init-01/exp05-post-mlp-scale-parity`) sets every `post_mlp_scale` from
`mlp_out_scale_init` (0.5) to `attn_out_scale_init` (2.0), a x4 change. This rule
goes half the way in log scale: the geometric mean sqrt(2.0 * 0.5) = 1.0, a x2 change.
At init (130m, random tokens) this puts the MLP branch RMS level with the attention
branch RMS, where the reference has attention about 2x and job 40 has MLP about 4x.
No random numbers; every value comes from cfg and roles.
"""
import math


def init_weights(model, cfg, seed):
    del seed
    if not cfg.get("sublayer_scale"):
        return
    target = math.sqrt(float(cfg["attn_out_scale_init"]) * float(cfg["mlp_out_scale_init"]))
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] == "mlp_out_scale_init":
            param.fill_(target)
