"""Round-3 arm 2 (staged): init-01 job 40 (post_mlp_scale <- attn_out_scale_init) + init-07 job 17/76 (full-attention
dyn_sconv_proj x sconv_init_std).

= init-01/exp05-post-mlp-scale-parity@721c63b (init.py 40dc4ee2) plus init-07/exp02-dyn-sconv-std@43f3285 (init.py
9bc5a1ad), each rule verbatim. The parts touch disjoint tensors (post_mlp_scale vectors; dyn_sconv_proj matrices) and
neither reads the other's tensors, so the result is bit-identical to each part applied alone on its own tensors.
"""
import torch


def _post_mlp_scale_parity(model, cfg):
    # init-01/exp05-post-mlp-scale-parity (job 40, w9754), verbatim rule.
    if not cfg.get("sublayer_scale"):
        return
    target = float(cfg["attn_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] == "mlp_out_scale_init":
            param.fill_(target)


def _dyn_sconv_std(model, cfg):
    # init-07/exp02-dyn-sconv-std (job 17 w9697, job 76 w9741; init.py 9bc5a1ad), verbatim rule.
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
