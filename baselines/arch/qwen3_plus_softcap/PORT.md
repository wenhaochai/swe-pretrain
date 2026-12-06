# `qwen3_plus_softcap`: Qwen3 130M + Asymmetric Logit Soft-Capping — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **Base Model & Trainer**: [`baselines/qwen3_130m/`](../../qwen3_130m/) (`train.py`, `model.py`) in `wenhaochai/swe-pretrain`
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **Speedrun Component Source**: [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
   - Asymmetric sigmoid logit rescaling `23 * sigmoid((logits + 5) / 7.5)` introduced in Speedrun `#54` (`2025-12-26_LogitRescale`, commit `0bf08b0`, PR `#181` by `@classiclarryd`; staged in [`baselines/speedrun/54_2025-12-26_LogitRescale/`](../../speedrun/54_2025-12-26_LogitRescale/)) and retained through `#92` (`2026-08-30_ANVIL2`, commit `f9b6266`, by `@DevenPzak`).
   - Upstream license: **MIT License**, Copyright (c) 2024 Keller Jordan.

## Component Adaptation and Changes (`# SWE-PreTrain:`)

1. **Exact train/eval/score parity (`train.py`, `model.py`)**:
   - `_ce_chunk` (`ChunkedCE`) computes `s = sigmoid((raw + 5.0) / 7.5)`, `logits = 23.0 * s`, cross-entropy on `logits`, and exact chain-rule gradient `d(loss)/d(raw) = d(loss)/d(logits) * (23.0 / 7.5) * s * (1.0 - s)`.
   - `evaluate()` in `train.py` and `_M.logits()` in `model.py` apply the identical `softcap_logits` helper. Includes `_cpu_varlen_causal_attn` for CPU execution.
2. **Zero parameter or optimizer change**: Every layer, initial tensor draw at `seed = 0`, and optimizer group is identical to `baselines/qwen3_130m`; trained for `4,959` full steps at `lr_mult = 1.0` (`--time_schedule 0`).

## Upstream MIT License Notice

Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
