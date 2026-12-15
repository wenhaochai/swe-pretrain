"""init-16/exp01-smear-gate-open: pre-trunk prefix-smear gate sign flip (`smear_bias.neg_()`).

In `Inkling2Mini.hidden` (`model.py:1355-1363`), right after `embed_norm` and before Layer 0
(and before `normed_blocks[0]`, the first `BlockAttnRes` summary feeding `50%` of `L3` and
`25%` of `L9` `32k` full-attention inputs), the Modded-NanoGPT causal lag-1 prefix-smear module
mixes each intra-document token with its immediate predecessor (`same1_t = 1` within a document):

    g_sm(x_t) = 0.20 * sigmoid(<smear_proj, x_t> + smear_bias)
    h_t^(0)   = (1 - g_sm(x_t)) * x_t + g_sm(x_t) * x_{t-1} * same1_t

Reference init sets `smear_proj = 0` and `smear_bias = -2.0`, starting the gate nearly closed
(`g_sm = 0.20 * sigmoid(-2.0) = 0.02384`, post-RMSNorm lag-1 amplitude `sin(phi) = 0.0244`,
lag-1 energy `0.059%`), where early current-token loss gradients outweigh downstream lag-1
routing before induction circuits form (`dL/db >= 0`, keeping `smear_bias` trapped near `-2.0`).

Negating the single scalar parameter `smear_bias` (`-2.0 -> +2.0`, exact `1.000000x` parameter
norm, zero magic float constants, zero RNG draws, `289/290` tensors bit-identical) opens the
step-0 causal prefix-smear gate to `g_sm = 0.20 * sigmoid(+2.0) = 0.17616` (`sin(phi) = 0.2093`,
`8.57x` lag-1 amplitude / `73.5x` lag-1 energy into `B_0 -> L0..L_last` including `32k` full
attention `L3/L9`) while preserving `cos(phi) = 0.9779` (`97.8%`) current-token RMS amplitude
and matching `sigmoid(+2.0) * (1 - sigmoid(+2.0)) == sigmoid(-2.0) * (1 - sigmoid(-2.0))` slope
for token-selective `smear_proj` learning across `130m`, `300m`, `520m`, and `1_2b`.
"""
import torch


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if roles[name]["kind"] == "smear" and param.numel() == 1:
                param.neg_()
