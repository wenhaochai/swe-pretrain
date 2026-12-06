# `gau_pp`: GAU++ Multi-Head Hybrid GAU Trunk — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **SWE-PreTrain Speedrun Autoresearch Swarm (`sr` agents: `sr-40` hybrid GAU + SwiGLU ancestor, `sr-53` `MHGAU` trunk)**
   - Authors: SWE-PreTrain authors and speedrun autoresearch swarm agents
   - Foundational GAU reference: Weizhe Hua, Zihang Dai, Hanxiao Liu, Quoc V. Le (2022), *Transformer Quality in Linear Time* (<https://arxiv.org/abs/2202.10447>)
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **SWE-PreTrain Reference Trainer (`baselines/qwen3_130m/train.py`)**
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.

## Scaled Configuration and Protocol Changes (`# SWE-PreTrain:`)

1. **Architecture-only isolation**: Extracts the `MHGAU` + `SwiGLU` trunk in exact eager PyTorch (with FlashAttention-3 varlen on CUDA and an exact FP32 SDPA fallback on CPU), omitting all non-architecture swarm tricks (custom 32K BPE, extra data, 9-category role loss weighting, MTP-2/3 auxiliary heads, z-loss, SWA, 3-stage sequence curriculum, and test-time adaptation).
2. **Iso-parameter ~130M scaling (`22,927,103` non-embedding parameters, `+0.47%` vs `qwen3_130m`)**:
   - `d_model = 512`, `8` query/KV heads of `head_dim = 64` (`H * hd = d_model`, divisible by 4 for the 1:3 plain/holo head split), `2` gate groups per head, `rope_dim = 32` (`theta = 1,000,000`), `layers = 6` (one full period of the window schedule `1024, 2048, 4096, 8192, 2048, full`, with Holo-PPM on layers `2..5` and U-net skips `0->5, 1->4, 2->3`), and `mlp_dim = 1,120`.
   - Uses a 10-level parallel Hillis-Steele scan (`holo_scan`) for the per-document complex leaky recurrence (`|g| < 0.9`, `0.9^1024 < 1e-46` below FP32 machine epsilon).
3. **Fixed trainer & schedule (`train.py`)**: Uses `baselines/qwen3_130m/train.py` (`MuonH` on all 54 2-D layer matrices, `AdamH` on `lm_head`, `Adam` on `embed` and all 1-D norms/gates/scales/holo/recency vectors; `lr_mult = 1.0`, `4,959` steps x `16 x 32,768` tokens, `--time_schedule 0`, with CPU `gloo` fallback for unit tests).

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
