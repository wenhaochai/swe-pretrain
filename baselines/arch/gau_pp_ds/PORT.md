# `gau_pp_ds`: GAU++ + DualSurface Lexical Slice Sharing — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and License

1. **SWE-PreTrain Speedrun Autoresearch Swarm (`sr` agents: `sr-40` hybrid GAU + SwiGLU ancestor, `sr-51` / `sr-53` `MHGAU` trunk & `DualSurface` `lexical.py`)**
   - Authors: SWE-PreTrain authors and speedrun autoresearch swarm agents
   - Foundational GAU reference: Weizhe Hua, Zihang Dai, Hanxiao Liu, Quoc V. Le (2022), *Transformer Quality in Linear Time* (<https://arxiv.org/abs/2202.10447>)
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.
2. **SWE-PreTrain Reference Trainer (`baselines/qwen3_130m/train.py`) and `baselines/arch/gau_pp`**
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.

## Scaled Configuration and Protocol Changes (`# SWE-PreTrain:`)

1. **Single-toggle addition over `baselines/arch/gau_pp` (`CONFIG["dual_surface"] = True`)**:
   - Inverts the GPT-2 byte-level BPE map on `<data>/tokenizer/tokenizer.json` (`128,256` tokens) so each regular BPE piece maps `[256:384]`, `[384:448]`, and `[448:512]` to the lowest token ID sharing its stripped lowercase stem, digit-masked 3-byte prefix, and digit-masked 3-byte suffix (special tokens `>= 128000` map only to themselves).
   - In `train.py`, `ChunkedCE` evaluates `model.head_weight()` (composed `lm_head`), maps the gradient back to the underlying `lm_head.weight` rows via the exact adjoint `scatter_surface_grad_` before `all_reduce`, includes representative rows in the sparse `embed.weight` `all_reduce`, and calls `model.fold_surface()` after training so the saved `model.pt` uses standard `[128256, 512]` `embed` and `lm_head` matrices.
2. **Unchanged trunk & trainer**: All 6 GAU++ + SwiGLU layers (`22,927,103` non-embedding parameters), `MuonH` / `AdamH` / `Adam` hyperparameters (`lr_mult = 1.0`), and `4,959`-step schedule are identical to `baselines/arch/gau_pp`.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
