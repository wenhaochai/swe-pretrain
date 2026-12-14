"""init-07/exp02-dyn-sconv-std: pin full-attention `dyn_sconv_proj` (`k_sconv_proj, v_sconv_proj`) to `sconv_init_std`.

In `Inkling2Mini.init_weights` (`model.py:1280-1294`), sliding-window attention layers (`10` of `12` layers at `130m`)
initialize their 4-tap short-convolution weights `k_sconv` and `v_sconv` with `sconv_init_std = 0.02`, giving `99.88%`
sharp single-token `K(t)` and `V(t)` (`(0.02 * lags + x_t) / sqrt(5)`).

In full-attention global retrieval layers (`L3, L9` at `130m` — the only long-range `<tool_result> -> <tool_call>` copy
layers), `k_sconv_static` and `v_sconv_static` are zeroed, while `k_sconv_proj` and `v_sconv_proj` (`[4 * KV, D]`) fall
through to the generic `isinstance(m, nn.Linear)` `1 / sqrt(D)` initialization, producing dynamic 4-tap weights
`dyn_w = F.linear(dyn_in, w_proj)` (`model.py:672-682`) with per-tap `RMS = 1.0` (`50x` larger than `sconv_init_std`)
and `sum_{j=0}^3 E[w_j^2] = 4.0`.

Because `ShardedInklingMuonH` (`muon_wd = 0.0`) pins every 2D block parameter (`group == "muonh"`) onto its exact
initial Frobenius sphere `||W_t||_F == ||W_0||_F` across all `4,959` training steps with no scalar Adam gain, full-
attention `k_sconv_proj` and `v_sconv_proj` are mathematically prevented from ever shrinking below `sum E[w_j^2] == 4.0`,
permanently smearing `~60%` of every global `K(t)` and `V(t)` across 4 adjacent tokens `[t, t-1, t-2, t-3]`. Scaling
`kind == "dyn_sconv_proj"` by `cfg["sconv_init_std"]` (`0.02`) restores `99.88%` single-token K/V sharpness while
preserving full `MuonH` directional tap learning across `130m, 300m, 520m, 1_2b`.
"""
import torch


def init_weights(model, cfg, seed):
    sconv_std = float(cfg["sconv_init_std"])
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if roles[name]["kind"] == "dyn_sconv_proj":
                param.mul_(sconv_std)
