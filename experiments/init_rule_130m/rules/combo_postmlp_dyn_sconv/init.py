"""Two-rule combination: `post_mlp_scale_parity` (`post_mlp_scale <- attn_out_scale_init`) + `dyn_sconv_std` (full-attention
`dyn_sconv_proj` x `sconv_init_std`).

Combines `post_mlp_scale_parity` and `dyn_sconv_std`, each rule verbatim. The parts touch disjoint tensors
(`post_mlp_scale` vectors; `dyn_sconv_proj` matrices) and neither reads the other's tensors, so the result is
bit-identical to each part applied alone on its own tensors.
"""
import torch


def _post_mlp_scale_parity(model, cfg):
    # `post_mlp_scale_parity`, verbatim rule.
    if not cfg.get("sublayer_scale"):
        return
    target = float(cfg["attn_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] == "mlp_out_scale_init":
            param.fill_(target)


def _dyn_sconv_std(model, cfg):
    # `dyn_sconv_std`, verbatim rule.
    sconv_std = float(cfg["sconv_init_std"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        if roles[name]["kind"] == "dyn_sconv_proj":
            param.mul_(sconv_std)


def init_weights(model, cfg, seed):
    del seed
    with torch.no_grad():
        _post_mlp_scale_parity(model, cfg)
        _dyn_sconv_std(model, cfg)
