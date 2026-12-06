# Speedrun #69: 2026-02-02_KernelTuning, SWE-PreTrain 32K port

- Record: Kernel Optimizations (`2026-02-02_KernelTuning`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #69 (1.528 minutes)
- Date: 2026-02-02 (`02/02/26`)
- Contributors: @EmmettBicker & AI System Aster
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/866e243 (commit `866e243`, `records/track_1_short/2026-02-02_KernelTuning/25afb73a-332f-4d69-b9ab-f6261497f2d8.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `866e243` ("[New Record] Kernel Optimizations by AI System Aster (-0.4s) (#217)"), PR #217, by `@EmmettBicker` & AI System Aster.
- Record log: `records/track_1_short/2026-02-02_KernelTuning/25afb73a-332f-4d69-b9ab-f6261497f2d8.txt`. Both `orig_train.py` (1815 lines) and `orig_triton_kernels.py` (544 lines) are extracted verbatim from the top of that record log (recorded before PR #207/#216 rebases in `866e243`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1555 steps (1515 scheduled + 40 extension), 1.528 min (91.68 s) record time (95.879 s, val CE 3.2807 in the single saved re-run log `25afb73a`; 9-run val CE mean 3.2780, p=0.0004).
- Recipe: same model and optimizer schedule as #66 (11 layers, width 768, paired-head attention `[0, 2, 5, 9]`, fused `5 * vocab_size` value embeddings, CPU bigram hash `5 * vocab_size`, NorMuon + Adam, `lm_head`/`embed` untied at step 1011, FP8 `lm_head`), with Triton kernel optimizations in `triton_kernels.py` (`XXT_kernel` and `ba_plus_cAA_kernel` coalesced loads + `tl.trans` + `num_warps=8`, and `fused_softcapped_entropy_{fwd,bwd}_kernel` reciprocal precomputation + `BLOCK_SIZE=4096`).
- Expected step count here: 1555 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`), preserving the recipe's `5 * vocab_size` ratio and 8-GPU sharding divisibility (`80,160` rows/rank).
   - `triton_kernels.py` is byte-identical to `orig_triton_kernels.py` (`BLOCK_SIZE=4096` masks `cols < n_cols` cleanly at `n_cols = 128256` and uses `int64` row pointers).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), with right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, keeping SDPA shape/strides/backend invariant to future `BOS`/`EOS` splits) in place of `flash_attn_varlen_func`, plain bf16 `relu(x @ W1^T)^2 @ W2` in place of the Triton MLP kernel, `NC.chunked_logits` (4,096-row chunks) for `lm_head + softcap`, and `[None]` batch-1 return instead of `torch.stack`. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`).
   - Uses `get_kernel("kernels-community/flash-attn3", version=1)` (`docs/PORTING_32K.md`: `kernels 0.19` requires an explicit version and compute nodes run offline against the cached torch 2.10 FA3 build).
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 8,192 rows so `[262144, 128256]` fp32 logits (134.5 GB per GPU, `> 2^31` elements) are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1555 steps consume 550.50M of 2.07B train tokens (~0.27 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` (was `2048`).
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]` so paired heads also have full 32,768-token causal reach). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..504): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.0x).
     - Stage 1 (steps 505..1009): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.0x).
     - Stage 2 & extension (steps 1010..1554): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.3%).
     - Total tokens over 1555 steps: `412,876,800 -> 550,502,400` (+33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Keeps each step's detached training loss tensor on GPU (normalized by the step's active MTP weight × token count sum to nats/token) alongside `clock.steps()` and `clock.total()` after `clock.stop()`, all-reduces across ranks after the clocked loop ends, and writes all 1,555 steps to `<out>/train_curve.jsonl` via `swe_pretrain_common.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
