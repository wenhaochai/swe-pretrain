"""init-09 exp01 `k-at-clip`: reference init, then every `k_proj` radius set so the expected per-head key norm after
the short conv equals the L2 clip threshold (`qk_l2_clip_threshold`).

Why: `k_proj` has no Adam gain after it, and its Frobenius norm is pinned by MuonH. At the reference radius the
short conv shrinks keys to |k| ~ 3.5 (sliding) / ~5.7 (full) per head, far below the clip 16, so the largest
reachable attention logit is |q| |k| / sqrt(hd) <= 16 * 3.5 / 8 = 7 for the whole run (q_scale can only raise |q|
to the clip). At |k| ~ clip the clip acts as a key normalization (QK-norm-like) and q_scale sets the temperature.

The expected key norm is computed from the tensors themselves (input is RMS-normed with gain `*input_layernorm`):
E|k_c|^2 = sum_j W_cj^2 g_j^2 for the raw channel, times the short-conv gain of the channel:
  sliding  `(conv(x) + x) / sqrt(5)`:            ((1 + w0)^2 + w1^2 + w2^2 + w3^2) / 5
  full     `(dyn_conv(x) + x) / 3`, taps = static + W_sconv x:  ((1 + s0)^2 + |r0|^2 + sum_{t>0} (s_t^2 + |r_t|^2)) / 9
Everything else is the reference. Only shapes from `cfg` / tensors are used (works at every ladder size).
"""
import math

import torch


def _key_norm(P, cfg, li, kind):
    pre = f"layers.{li}."
    W = P[pre + "k_proj.weight"].double()
    KV, hd = cfg["kv_heads"], cfg["head_dim"]
    S = cfg["sconv_kernel_size"]
    if kind == "sliding":
        g = P[pre + "input_layernorm"].double()
        raw = (W * W * (g * g)[None, :]).sum(dim=1)                       # [KV*hd]
        w = P[pre + "k_sconv"].double().reshape(S, KV * hd)              # taps per channel
        gain = ((1.0 + w[0]) ** 2 + (w[1:] ** 2).sum(dim=0)) / 5.0
    else:
        g = P[pre + "k_input_layernorm"].double()
        raw = (W * W * (g * g)[None, :]).sum(dim=1)
        s = P[pre + "k_sconv_static"].double().reshape(S, KV * hd)
        Wd = P[pre + "k_sconv_proj.weight"].double()                      # [KV*S, D], dyn tap = row . x
        r2 = (Wd * Wd * (g * g)[None, :]).sum(dim=1).reshape(KV, S)      # E dyn_tap^2 per head, tap
        r2c = r2.repeat_interleave(hd, dim=0).T                           # [S, KV*hd]
        gain = ((1.0 + s[0]) ** 2 + r2c[0] + (s[1:] ** 2 + r2c[1:]).sum(dim=0)) / 9.0
    per_head = (raw * gain).reshape(KV, hd).sum(dim=1)                    # E|k_head|^2
    return float(per_head.mean().sqrt())


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    clip = float(cfg["qk_l2_clip_threshold"])
    for li in range(cfg["layers"]):
        kn = _key_norm(P, cfg, li, cfg["kinds"][li])
        P[f"layers.{li}.k_proj.weight"].mul_(clip / kn)
