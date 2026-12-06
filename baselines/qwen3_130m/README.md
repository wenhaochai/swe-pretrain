# `qwen3_130m`: Qwen3 + MuonH Open-Track Reference Baseline (`154.2M` Total Parameters)

`train.py` and `model.py` implement a 154.2M-parameter Qwen3 Transformer (`22.8M` non-embedding parameters plus untied `128,256 x 512` `embed` and `lm_head`; directory named `qwen3_130m` from its 100K-vocab configuration) trained from scratch at 32,768-token context with MuonH / AdamH / Adam inside the `900.0 s` SWE-PreTrain training clock:

```bash
torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>
```

## Recipe Summary

| Component | Configuration |
|---|---|
| Architecture | Qwen3 = Llama + per-head QK RMSNorm; hidden 512, SwiGLU MLP 1792, 6 layers, 8 heads = 8 KV heads, `head_dim = 64`, no biases, untied `lm_head`, vocab 128,256 |
| Normalization | Pre- and post-sublayer RMSNorm (`hybrid_norm`), `eps = 1e-5`, weight applied in float32 |
| Rotary embeddings | RoPE `theta = 500,000`, rotate-half, positions `0 .. T - 1` within each 32,768-token window |
| Initialization | Truncated normal `(-3, 3) * 1 / sqrt(fan_in)` for linear layers and `* 1 / 512` for embeddings (`embed` and `lm_head` share the initial normal draw) |
| Data stream | 32,768-token windows over `train/tokens.bin` in a coprime linear permutation, cycling on exhaustion; 16 windows per step (2 per GPU = 524,288 tokens/step) |
| Document masking | Strictly causal within each document (`cu_seqlens` resets at every window boundary and after every `EOS = 128001` token); loss on positions `0 .. T - 2` of each window |
| Optimizer | **MuonH** on 2D block weights (Nesterov momentum `0.95`, 5-step Newton-Schulz, Frobenius-norm-preserving update), **AdamH** on `lm_head` (`betas = (0.9, 0.98)`, `eps = 1e-20`, norm-preserving update), **Adam** on embeddings and 1D norms (`betas = (0.9, 0.98)`, `eps = 1e-20`, `wd = 0.0`); per-group gradient norm clip `1.0` |
| Schedule | Peak LR `0.02 * lr_mult` (MuonH, AdamH) and `0.008 * lr_mult` (Adam), `lr_mult = 0.5`; constant for 20% of progress, then linear decay to `0` over 4,959 planned steps; time-aware progress `max(step, steps * clock.total() / budget)` so decay finishes inside `900.0 s` |
| Precision & kernels | Float32 master weights and optimizer states, bfloat16 compute, float32 chunked softmax cross-entropy (`8,192`-row chunks), `torch.compile` on dense sublayers, FlashAttention-3 varlen (`kernels-community/flash-attn3`, `version=1`), overlapped async gradient all-reduces with sparse active-row embedding reduction |

## Throughput on 8xH100 80GB

- **Step time:** ~0.188-0.190 s/step at 524,288 tokens/step (~2.76-2.78M tokens/s, ~4,742-4,783 steps in 900 s).
- **Dev AgenticBPB:** `0.2052` on `--seed 0` (`0.2067 +/- 0.0016` across 4 seeds `0..3`).
- **Scoring (`model.py`):** `M.bos_id = None`, `M.context = 32768`, 4,096-row chunked float32 `lm_head` projection, lossless roundtrip check, and `0.0` max causal difference.

## Requirements

- `torch >= 2.4` (tested with `torch 2.10+cu128`) with CUDA + NCCL on Hopper (`sm_90`, e.g. 8xH100) GPUs; both `train.py` and `model.py` scoring invoke FlashAttention-3 varlen (`--gpus >= 1`)
- `kernels` package with `kernels-community/flash-attn3` (`version=1`) pre-cached in the local Hugging Face cache (`python data/download_dev.py --kernels-only`) when running offline (`HF_HUB_OFFLINE=1`)

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
