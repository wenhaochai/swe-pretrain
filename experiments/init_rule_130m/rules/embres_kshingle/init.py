"""Wave-2 Paired Reference-Draw Key Shingle (P18d_D1): embed * 0.5*sqrt(D) + 12-tensor causal K-gram key shingle.

Tests adding the 12-tensor deterministic causal K-gram key short-conv shingle (`k_sconv` on sliding layers +
`k_sconv_static` on full-attention layers, `0` `q_proj`/`o_proj`/`v_sconv` edits) on top of paired reference-draw
`embed * 0.5*sqrt(hidden)` (paired deterministically against `init-10/embrescale05` on the reference `embed` draw;
`13 / 290` tensors at `130m`/`300m`, `25 / 574` at `520m`, `19 / 432` at `1_2b`).
"""
import math
import torch


def _set_causal_kgram_shingle(param: torch.Tensor, kv_heads: int, hd: int) -> None:
    k_taps = int(param.shape[0])
    w = torch.zeros_like(param, dtype=torch.float32)
    if k_taps > 1:
        for g in range(kv_heads):
            base = g * hd
            for j in range(hd):
                lag = j % k_taps
                if lag > 0:
                    w[0, 0, base + j] = -1.0
                    w[lag, 0, base + j] = 1.0
    param.copy_(w.to(dtype=param.dtype))


def init_weights(model, cfg, seed):
    del seed
    emb_scale = 0.5 * math.sqrt(float(cfg["hidden"]))
    kv_heads = int(cfg["kv_heads"])
    hd = int(cfg["head_dim"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        kind = info["kind"]
        group = info["group"]
        if kind == "sconv_taps" and (name.endswith(".k_sconv") or name.endswith(".k_sconv_static")):
            _set_causal_kgram_shingle(param, kv_heads, hd)
        elif group == "adam" and kind == "embed" and param.ndim == 2:
            param.mul_(emb_scale)
