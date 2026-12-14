import math
import torch


def init_weights(model, cfg, seed):
    """Variance-exact unit-circle (+pi/4) causal 4-gram rotation on `post_mlp_sconv` (`[K, 1, D]`).

    Addresses the 50% current-token MLP width-cut risk of pure delay shingling (`exp03`):
    In `static_sconv(out, w) = (conv(out, w) + out) / sqrt(5)` (`model.py:635-650`), any unit-circle tap pair
    `(1 + w[0, 0, c], w[lag, 0, c]) = (cos(theta), sin(theta))` preserves exact `1/5` step-0 per-channel variance
    (`cos^2(theta) + sin^2(theta) = 1`) while retaining `cos(theta) * out_{t, c}` instantaneous current-token
    SwiGLU MLP signal on 100% of channels.

    For each `post_mlp_sconv` tensor of shape `[K, 1, D]` with `period = K` and `theta = +pi/4`
    (`cos(theta) = sin(theta) = 1 / sqrt(2)`):
      - `1 / K` (`25%` at `K = 4`) of channels (`slot == 0`) keep `w[:, 0, c] = 0` -> crisp lag-0 `out_{t, c} / sqrt(5)`.
      - `(K - 1) / K` (`75%` at `K = 4`, `1 / K` each on causal lags `1..K-1`) set
        `w[0, 0, c] = 1 / sqrt(2) - 1` and `w[slot, 0, c] = 1 / sqrt(2)` ->
        `((out_{t, c} + out_{t - slot, c}) / sqrt(2)) / sqrt(5)` inside `<eos>`-isolated documents, giving 100% of
        MLP channels nonzero current-token `out_t` response plus equal-energy causal lag coverage across `1..K-1`.
    """
    roles = cfg["roles"]
    inv_sqrt2 = 1 / math.sqrt(2)
    c0 = inv_sqrt2 - 1
    s0 = inv_sqrt2
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if (
                role["group"] == "adam"
                and role["kind"] == "sconv_taps"
                and name.endswith(".post_mlp_sconv")
                and param.ndim == 3
            ):
                k_taps, _, d_chan = param.shape
                if k_taps >= 2:
                    period = int(k_taps)
                    w = torch.zeros_like(param, dtype=torch.float32)
                    chans = torch.arange(d_chan, device=param.device)
                    slots = chans % period
                    for lag in range(1, period):
                        mask = slots == lag
                        w[0, 0, mask] = c0
                        w[lag, 0, mask] = s0
                    param.copy_(w.to(param.dtype))
