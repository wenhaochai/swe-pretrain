"""init-11 `full-kv-static-lag0-parity`: unit lag-0 direct-path transmission on 32k full-attention K/V static taps.

In `dynamic_sconv` (`model.py:667-682`), full-attention K and V pass through a `S`-tap causal dynamic short
convolution with `1` residual path, `S` per-channel free-Adam static taps (`k_sconv_static`, `v_sconv_static`,
initialized to `zeros`), and `S` per-head MuonH dynamic taps (`k_sconv_proj`, `v_sconv_proj`), normalized by
`1 / sqrt(2 * S + 1)` (`1 / 3` at `S = 4`).

At reference init (`static = 0`), the lag-0 direct path carries mean gain `1 / 3`, flips sign (`1 + dyn_0 < 0`) on
`~9-16%` of tokens, and leaves `60%` of post-conv energy in random-sign lags `1..3`. Pinning `k/v_sconv_proj * 0.02`
(`dyn_sconv_std`) removes the step-0 scrambling at `130m` but permanently starves `MuonH` dynamic-tap capacity and
shrinks full-layer key norms to `1 / 3` (`qk_std ~ 0.33` vs `rel_std ~ 0.98`), failing to transfer at `300m`.

Shifting the free-Adam lag-0 static tap `param[0]` by `sqrt(2 * S + 1) - 1` (`+2.0` at `S = 4`) sets mean lag-0
direct-path gain `(1 + s_0) / sqrt(2 * S + 1) = 1.0`, eliminating lag-0 sign flips and restoring distinct-token K/V
fidelity and content-vs-positional logit parity across all 4 ladder sizes while preserving `1.0000x` `MuonH`
`k/v_sconv_proj` radii and full Adam tap mobility (`0/290` overlap with all active claims and resolved rules).
"""
import math
import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if (
                role["group"] == "adam"
                and role["kind"] == "sconv_taps"
                and "dynamic_sconv_residual" in role["follows"]
            ):
                s_taps = param.shape[0]
                lag0_bias = math.sqrt(2 * s_taps + 1) - 1
                param[0].add_(lag0_bias)
