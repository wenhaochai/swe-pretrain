# `inkling_2_mini_p1`: Inkling 2 Mini Single-Pass (`loop_num_passes = 1`) — SWE-PreTrain Architecture Ablation Port

## Sources, Authors, and Licenses

1. **`Interactive-Active-AI/NextTransformer` (`nexttransformer/methods/inkling_rel/`)**
   - Repository & commit: <https://github.com/Interactive-Active-AI/NextTransformer> at commit `3165d26a81e35de5979dfda8f039ed7bf4d3f75b`
   - Authors: NextTransformer contributors
   - License: **MIT License**, Copyright (c) 2026 NextTransformer contributors (also incorporates `nanochat`, MIT License, Copyright (c) 2025 Andrej Karpathy, and `modded-nanogpt`, MIT License, Copyright (c) 2024 Keller Jordan).
2. **Official Inkling 2 Mini Configuration and `transformers` Modeling Reference**
   - Model card & config: <https://huggingface.co/thinkingmachines/Inkling-2-Mini> at commit `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (Thinking Machines Lab, Inc.)
   - Modeling code: <https://github.com/huggingface/transformers> (`src/transformers/models/inkling2_loop/{configuration,modeling,modular}_inkling2_loop.py`) at commit `b62646bbda836d467060b7e3d64028202079b77d` (Copyright 2026 the HuggingFace Team)
   - Technical report: Thinking Machines Lab, *Introducing Inkling 2 Mini* (<https://thinkingmachines.ai/news/inkling-2-mini/>)
   - License: **Apache License 2.0** (full license text in [`../../../LICENSES/Apache-2.0.txt`](../../../LICENSES/Apache-2.0.txt)).
3. **SWE-PreTrain Reference Trainer (`baselines/qwen3_130m/train.py`)**
   - License: **MIT License**, Copyright (c) 2026 SWE-PreTrain authors.

## Scaled Configuration and Protocol Changes (`# SWE-PreTrain:`)

1. **Single-pass ablation (`loop_num_passes = 1`)**: Runs the 12 physical layers (`3` prelude + `6` core + `3` coda) once per token (`12` logical visits: `10` sliding-1024 + `2` full-32K) instead of repeating the 6 core layers 3 times (`24` logical visits). Cross-pass `message_queries` and `MessageGate` parameters (used only on pass 2+) are frozen during single-pass training so optimizer groups see no `None` gradients.
2. **Iso-parameter ~130M dense scaling (`22,772,352` non-embedding parameters)**:
   - Language backbone only, `d_model = 512`, `12` physical layers (`n_layers_per_attn_res_block = 3`), `6` query heads and `2` KV heads (`3:1` GQA, `head_dim = 64`), `qk_l2_clip_threshold = 16.0` (`2 * sqrt(64)`), `d_rel = 16`, `rel_l2_clip_threshold = 8.0`, `rel_extent = 1,024`, `sliding_window_size = 1,024`, `sconv_kernel_size = 4`, `loop_gate_rank = 16`.
   - Replaces the 128-expert top-8 MoE FFN with one dense Softcapped SwiGLU FFN (`gate_cap = 4.0`, `up_cap = 25.0`, `inter = 672`) with zero auxiliary losses.
   - Uses the default 128,256-vocab Marin / Llama 3 tokenizer (`embed` + untied linear `lm_head` = `131,334,144` parameters) and 32,768-token packed-document context (`cu_seqlens` resets at window starts and after `EOS = 128001`, isolating both attention and 4-tap short convolutions across document boundaries).
3. **Self-contained Triton & CPU kernels**: Implements a tiled forward/backward Triton kernel for GQA + per-document causal/sliding masking + recomputed `1,024`-lag relative bias + per-token attention sinks on CUDA GPUs, with an exact FP32 PyTorch fallback on CPU.
4. **Fixed trainer & schedule (`train.py`)**: Uses `baselines/qwen3_130m/train.py` (`MuonH` on 2-D layer matrices, `AdamH` on `lm_head`, `Adam` on `embed`, 1-D norms/scales, and 3-D AttnRes queries / short-conv taps; `lr_mult = 1.0`, `4,959` steps x `16 x 32,768` tokens = `2.60B` tokens, step-based schedule `--time_schedule 0`, plus CPU `gloo` fallback for unit tests).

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
