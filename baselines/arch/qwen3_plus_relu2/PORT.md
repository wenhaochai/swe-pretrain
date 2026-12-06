# `qwen3_plus_relu2`: Qwen3 130M + Iso-Parameter ReLU^2 MLP — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **Base Model & Trainer**: [`baselines/qwen3_130m/`](../../qwen3_130m/) (`train.py`, `model.py`) in `wenhaochai/swe-pretrain`
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **Speedrun Component Source**: [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
   - `ReLU^2` MLP (`relu(x @ W1^T)^2 @ W2^T`, after Primer, So et al., 2021) introduced in `modded-nanogpt` Speedrun `#05` (`2024-10-14_ModernArch`, commit `d80ac8e`, by `@Grad62304977` and `@kellerjordan0`; staged in [`baselines/speedrun/05_2024-10-14_ModernArch/`](../../speedrun/05_2024-10-14_ModernArch/)), fused in `#59` (`2026-01-10_FusedLinearReLUSquare`, commit `647d498`, by `@andrewbriand8` and `@Joshrav21`; staged in [`baselines/speedrun/59_2026-01-10_FusedLinearReLUSquare/`](../../speedrun/59_2026-01-10_FusedLinearReLUSquare/)), and retained through `#92` (`2026-08-30_ANVIL2`, commit `f9b6266`, by `@DevenPzak`).
   - Upstream license: **MIT License**, Copyright (c) 2024 Keller Jordan.

## Component Adaptation and Changes (`# SWE-PreTrain:`)

1. **Exact iso-parameter & iso-FLOP width (`model.py`)**: Replaces `(gate_proj, up_proj, down_proj)` (`3 * 512 * 1,792 = 2,752,512` params/layer) with `(c_fc, c_proj)` computing `F.linear(F.relu(F.linear(h, c_fc).float()).square().to(bf16), c_proj)` at `inter = 2,688` (`2 * 512 * 2,688 = 2,752,512` params/layer), keeping non-embedding parameters at `22,820,096` (`0` parameter difference vs `qwen3_130m`). Includes `_cpu_varlen_causal_attn` for CPU execution.
2. **Optimizer routing & protocol schedule (`train.py`)**: `c_fc` and `c_proj` (`12` 2-D matrices) route automatically to `MuonH`; `flops_per_token` counts `2 * 2 * D * I` per MLP; trained for `4,959` full steps at `lr_mult = 1.0` (`--time_schedule 0`).

## Upstream MIT License Notice

Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
