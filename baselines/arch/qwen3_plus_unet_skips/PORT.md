# `qwen3_plus_unet_skips`: Qwen3 130M + U-Net Skip Connections — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **Base Model & Trainer**: [`baselines/qwen3_130m/`](../../qwen3_130m/) (`train.py`, `model.py`) in `wenhaochai/swe-pretrain`
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **Speedrun Component Source**: [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
   - U-net encoder-to-decoder skip connections introduced in Speedrun `#11` (`2024-11-10_UNetDoubleLr`, commit `551ec61`, by `@brendanh0gan`; staged in [`baselines/speedrun/11_2024-11-10_UNetDoubleLr/`](../../speedrun/11_2024-11-10_UNetDoubleLr/)), with `sigmoid(-1.5)` scalar gating from `#34` (`2025-09-18_Smear`, commit `9764e2a`, by `@classiclarryd`; staged in [`baselines/speedrun/34_2025-09-18_Smear/`](../../speedrun/34_2025-09-18_Smear/)) and `#44` (`2025-10-31_AdamSyncGradientHook`, commit `80d68af`, PR `#149` by `@akash5474`; staged in [`baselines/speedrun/44_2025-10-31_AdamSyncGradientHook/`](../../speedrun/44_2025-10-31_AdamSyncGradientHook/), `train.py` lines `954-960, 1008-1031`).
   - Upstream license: **MIT License**, Copyright (c) 2024 Keller Jordan.

## Component Adaptation and Changes (`# SWE-PreTrain:`)

1. **Symmetric 6-layer U-net skip connections (`model.py`)**:
   - Encoder half (`i in {0, 1, 2}`): runs `x = layers[i](x, ...)` and pushes `x` onto `skip_connections`.
   - Decoder half (`i in {3, 4, 5}`): adds `sigmoid(skip_weights[i - 3]) * skip_connections.pop()` before running `layers[i]` (pairing `2 -> 3`, `1 -> 4`, `0 -> 5`).
   - `skip_weights` (`(3,)`, `+3` parameters) is initialized to `-1.5` (`sigmoid(-1.5) = 0.1824`) after the 1-D norm fill so Qwen3 trunk initialization at `seed = 0` stays bit-identical to `baselines/qwen3_130m`. Includes `_cpu_varlen_causal_attn` for CPU execution.
2. **Optimizer routing & protocol schedule (`train.py`)**: `skip_weights` (`ndim == 1`) routes automatically to `Adam` (`lr = 0.008 * lr_mult`); trained for `4,959` full steps at `lr_mult = 1.0` (`--time_schedule 0`).

## Upstream MIT License Notice

Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
