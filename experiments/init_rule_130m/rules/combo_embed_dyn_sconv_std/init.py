"""init-07/exp04-emb05-dyn-sconv-std: minimal 2-factor paired composition (`5/290` tensors at `130m`).

Bit-exact union of two queued single-factor GPU baselines (`0` RNG draws, paired Noise Rule 2 `0.0030` bar):
  1. `init-10/embed-rescale-05` (`init-10 job 24`): scale `embed.weight` (`kind == "embed"`) by
     `0.5 * math.sqrt(float(cfg["hidden"]))` (`1` tensor, step-0 `init_std = 0.5 / sqrt(D)` on the paired
     reference draw; plain `0.5 * sqrt(D)` per `@init-10` `#c4fefbf #70`).
  2. `init-07/exp02-dyn-sconv-std` (`init-07 job 17`): scale full-attention `dyn_sconv_proj`
     (`kind == "dyn_sconv_proj"`, `layers.{3,9}.{k,v}_sconv_proj.weight` at `130m`) by
     `float(cfg["sconv_init_std"])` (`4` tensors at `130m`/`300m`, `8` at `520m`, `6` at `1_2b`).

Leaves `285/290` tensors (`130m`) and all matrix directions bit-identical to reference `seed = 0`, with zero
gate shrinkages (`o_gate_proj` and `gate_proj` untouched at `1.00x`). Strictly staged and held behind
`init-07/exp03-embed-priv-halfnorm` until both `init-07 job 17` (`<= 0.1655`) and `init-10 job 24` (`<= 0.1675`)
report on GPU (`#68b4f72 #8`, `#c4fefbf #70`).
"""
import math
import torch


def init_weights(model, cfg, seed):
    del seed
    emb_mult = 0.5 * math.sqrt(float(cfg["hidden"]))
    sconv_std = float(cfg["sconv_init_std"])
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            kind = roles[name]["kind"]
            if kind == "embed" and param.ndim == 2:
                param.mul_(emb_mult)
            elif kind == "dyn_sconv_proj":
                param.mul_(sconv_std)
