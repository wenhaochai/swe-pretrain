# `qwen3_plus_value_embeds`: Qwen3 130M + Untied Token Value Embeddings — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **Base Model & Trainer**: [`baselines/qwen3_130m/`](../../qwen3_130m/) (`train.py`, `model.py`) in `wenhaochai/swe-pretrain`
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **Speedrun Component Source**: [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
   - Token value embeddings introduced in Speedrun `#14` (`2024-12-04_ValueEmbed`, commit `77732eb`, by `@KoszarskyB`; staged in [`baselines/speedrun/14_2024-12-04_ValueEmbed/`](../../speedrun/14_2024-12-04_ValueEmbed/)), untied into 5 dedicated tables in `#63` (`2026-01-26-UntieValueEmbeddings`, commit `5040a96`, PR `#209` by `@photon_mz`; staged in [`baselines/speedrun/63_2026-01-26-UntieValueEmbeddings/`](../../speedrun/63_2026-01-26-UntieValueEmbeddings/)), with standalone per-head `[h[:6], ve[:6]]` gating from `#84` (`2026-05-19_FP8MLPUpProj`, commit `fc32155`, PR `#306` by `@sisovicm`; staged in [`baselines/speedrun/84_2026-05-19_FP8MLPUpProj/`](../../speedrun/84_2026-05-19_FP8MLPUpProj/), `train.py` lines `1131-1132, 1195, 1199-1200, 1340-1343`).
   - Upstream license: **MIT License**, Copyright (c) 2024 Keller Jordan.

## Component Adaptation and Changes (`# SWE-PreTrain:`)

1. **6-layer value-embedding schedule & gate (`model.py`)**:
   - Evaluating `[None, ve[0], ve[1], *([None] * (L - 6)), ve[2], ve[3], ve[4]]` at `L = 6` assigns `None` to layer `0` and untied `nn.Embedding(128256, 512)` tables `ve[0..4]` to layers `1..5`.
   - On layers `1..5`, `ve_gate = nn.Linear(12, 8, bias=False)` maps `cat([h[:, :6], ve[:, :6]], dim=-1)` through `2 * sigmoid(...)` and adds `ve_gate_out[:, :, None] * ve.view(N, 8, 64)` to `v` prior to FlashAttention.
   - `ve_gate.weight` (`trunc_normal(-3, 3) / sqrt(12)`) and `value_embeds` (`0.01 * trunc_normal(-3, 3)`) draw *after* the Qwen3 trunk so trunk initial weights match `baselines/qwen3_130m` bit-for-bit at `seed = 0`. Includes `_cpu_varlen_causal_attn` for CPU execution.
2. **Optimizer routing & sparse row all-reduce (`train.py`)**:
   - Routes all five `value_embeds` tables to `Adam` (`lr = 0.008 * lr_mult`) with exact sparse unique-row `all_reduce` over `loader.uniq` alongside `embed.weight`, while the five 2-D `ve_gate.weight` matrices (`+480` non-embedding parameters) route to `MuonH` (`lr = 0.02 * lr_mult`).
   - Trained for `4,959` full steps at `lr_mult = 1.0` (`--time_schedule 0`).

## Upstream MIT License Notice

Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
