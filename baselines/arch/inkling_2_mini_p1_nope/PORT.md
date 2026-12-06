# `inkling_2_mini_p1_nope`: Inkling 2 Mini Single-Pass NoPE — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and Licenses

1. **`Interactive-Active-AI/NextTransformer` (`nexttransformer/methods/inkling_rel/`)**
   - Repository & commit: <https://github.com/Interactive-Active-AI/NextTransformer> at commit `3165d26a81e35de5979dfda8f039ed7bf4d3f75b`
   - Authors: NextTransformer contributors
   - License: **MIT License**, Copyright (c) 2026 NextTransformer contributors.
2. **Official Inkling 2 Mini Configuration and `transformers` Modeling Reference**
   - Model card & config: <https://huggingface.co/thinkingmachines/Inkling-2-Mini> at commit `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (Thinking Machines Lab, Inc.)
   - Modeling code: <https://github.com/huggingface/transformers> (`src/transformers/models/inkling2_loop/{configuration,modeling,modular}_inkling2_loop.py`) at commit `b62646bbda836d467060b7e3d64028202079b77d` (Copyright 2026 the HuggingFace Team)
   - Technical report: Thinking Machines Lab, *Introducing Inkling 2 Mini* (<https://thinkingmachines.ai/news/inkling-2-mini/>)
   - License: **Apache License 2.0** (full license text in [`../../../LICENSES/Apache-2.0.txt`](../../../LICENSES/Apache-2.0.txt)).
3. **SWE-PreTrain Reference Trainer (`baselines/qwen3_130m/train.py`) and `baselines/arch/inkling_2_mini_p1`**
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.

## Scaled Configuration and Knockout Changes (`# SWE-PreTrain:`)

1. **Single-component NoPE knockout vs `inkling_2_mini_p1`**:
   - Removes `Inkling2LoopRelativePositionBias` (`rel_linear = Linear(512, 96)`, `rel_scale = [96]`, and `rel_proj = Linear(16, 1024)`, totaling `65,632` parameters per layer / `787,584` across 12 layers) from all 12 layers, with no RoPE or learned positional embedding added in its place.
   - Keeps `inter = 672` unchanged (`21,984,768` non-embedding parameters, `-3.58%` vs the `22.80M` target, within `22.8M +- 5%`) so every remaining layer width and block operation matches `inkling_2_mini_p1` 1-to-1.
2. **Unchanged architecture & trainer**:
   - `loop_num_passes = 1` over 12 physical layers (`3` prelude + `6` core + `3` coda), 5:1 sliding (`1,024`) / full (`32,768`) causal per-document attention, `6:2` GQA (`head_dim = 64`), Q/K L2 clipping, static/dynamic 4-tap causal short convolutions isolated at `EOS = 128001`, V unweighted RMSNorm, per-token attention sinks, sigmoid output gate, Block Attention Residuals, and dense Softcapped SwiGLU (`gate_cap = 4.0`, `up_cap = 25.0`).
   - Trained for `4,959` steps at `lr_mult = 1.0` (`16 x 32,768` tokens/step) with `MuonH` / `AdamH` / `Adam` (`baselines/qwen3_130m/train.py`, with CPU `gloo` fallback for unit tests).

## Upstream License Notices

### NextTransformer / SWE-PreTrain (MIT License)

Copyright (c) 2026 NextTransformer contributors
Copyright (c) 2026 SWE-PreTrain authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### Inkling 2 Mini / Hugging Face `transformers` (Apache License 2.0)

Copyright 2026 Thinking Machines Lab, Inc.
Copyright 2026 the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
