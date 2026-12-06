# `qwen3_plus_attn_gate`: Qwen3 130M + Sparse Attention Output Gate — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **Base Model & Trainer**: [`baselines/qwen3_130m/`](../../qwen3_130m/) (`train.py`, `model.py`) in `wenhaochai/swe-pretrain`
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **Speedrun Component Source**: [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
   - Introduced in Speedrun `#28` (`2025-08-23_SparseAttnGate`, commit `d7e16ad`, PR `#117` by `@classiclarryd`; staged in [`baselines/speedrun/28_2025-08-23_SparseAttnGate/`](../../speedrun/28_2025-08-23_SparseAttnGate/)).
   - Standalone formulation taken from Speedrun `#84` (`2026-05-19_FP8MLPUpProj`, commit `fc32155`, PR `#306` by `@sisovicm`; staged in [`baselines/speedrun/84_2026-05-19_FP8MLPUpProj/`](../../speedrun/84_2026-05-19_FP8MLPUpProj/), `train.py` lines `1161, 1198`).
   - Upstream license: **MIT License**, Copyright (c) 2024 Keller Jordan.

## Component Adaptation and Changes (`# SWE-PreTrain:`)

1. **Single-component addition (`model.py`)**: Adds `self.attn_gate = nn.Linear(12, 8, bias=False)` (`6 x 96 = 576` parameters) to each of the 6 Qwen3 blocks, multiplying FlashAttention output `o` (`[N, 8, 64]`) by `sigmoid(F.linear(h[:, :12], attn_gate.weight))[:, :, None]` immediately before `o_proj`. Includes `_cpu_varlen_causal_attn` so `model.py` and `train.py` run on CPU as well as Hopper GPUs.
2. **Initialization & optimizer routing (`model.py`, `train.py`)**: Draws `attn_gate.weight` *after* the Qwen3 trunk in `init_weights(seed)` (so trunk initial weights match `qwen3_130m` bit-for-bit at `seed = 0`) using `trunc_normal(-3, 3) / sqrt(12)` (`||W||_F = sqrt(8) > 0` for norm-preserving `MuonH`, symmetric mean `E[sigmoid(z)] = 0.5`). Routed as a 2-D block matrix to `MuonH`.
3. **Protocol schedule (`train.py`)**: Runs `4,959` full steps at `lr_mult = 1.0` (`16 x 32,768` tokens/step, `--time_schedule 0`).

## Upstream MIT License Notice

Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
