# Speedrun #52: 2025-12-21_SmoothedScalars (2.037 min), SWE-PreTrain 32K port

- Record: Smooth scalars via beta increase, decrease smear gate lr, freeze scalars during transitions, adam all reduce (`2025-12-21_SmoothedScalars`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #52 (2.037 minutes)
- Date: 2025-12-21 (`12/21/25`)
- Contributors: @ChrisJMcCormick
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/27ef9ef (commit `27ef9ef`, `records/track_1_short/2025-12-21_SmoothedScalars/12-21-Smoothed-Scalars/0bc6e909-8ee8-4ae3-ac62-0070e151a808.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #177, commit `27ef9ef` ("New Record - Smoothed Scalars and Smear Gate (#177)"), by `@ChrisJMcCormick`.
- Record log: `records/track_1_short/2025-12-21_SmoothedScalars/12-21-Smoothed-Scalars/0bc6e909-8ee8-4ae3-ac62-0070e151a808.txt`. `orig_train.py` is the exact 1,702-line `train_gpt.py` embedded at the top of that log; `orig_run.sh` is `run.sh` at `27ef9ef` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251210+cu126`, Triton `3.6.0`, 2,000 steps (`1,960` scheduled + `40` extension) in `122.066 s` (`2.034 min`; 7-run record mean `122.086 s` / `2.037 min` in README), final val loss `3.2793`, peak memory `29,634 MiB`.
- Recipe: 11 layers (attention skipped on layer 6), 6 heads of 128, model dim 768, tied `lm_head` / token embedding, 3 value embeddings (`[1, 2, None x 6, 0, 1, 2]`), smear gate in Adam (`lr_mul = 0.01`), separate scalar `DistAdam` (`betas = (0.9, 0.99)`) paused for 40 steps on schedule transitions, main `DistAdam` (`betas = (0.65, 0.95)`, `all_reduce` for params `< 1024` elements, odd steps only) + `NorMuon` (`lr = 0.023`, Polar Express, cautious weight decay `1.2`), partial key offset on long-window layers `(3, 10)`, layer 3->6 skip and layer-7 backout, FP8 `lm_head` (`x_s = 100/448, w_s = 1.5/448, grad_s = 0.75/448`), `30 * sigmoid(logits / 7.5)` softcap, bf16 training cross-entropy.
- Expected step count here: 2,000 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`).
   - Streams `<data>/{train,dev}/{tokens.bin,offsets.npy}` via `swe_pretrain_common` (`uint32` Marin token IDs, `BOS_ID = 128000` in place of GPT-2's `50256`), greedily packing `<= 32,768` session chunks via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) when `align_to_bos=True` and reading contiguous 32K-chunked slices when `align_to_bos=False`. Builds no new files or shards.
   - Pads `cu_seqlens` to the recipe's own FA3 document-slot count, `next_multiple_of_n(num_tokens_local // 300, n=128)`: 128 slots at 1 x 32K sequence per GPU and 256 at 2 (stage 2 and extension). A packed 32K sequence holds at most 9 documents, so no boundary is dropped.
   - Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0` keeps the record's unseeded behavior; non-zero `--seed` seeds CPU and CUDA RNGs after `dist.init_process_group`).
   - Validation stays every 250 steps and on the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`). Sizes `lm_head` and the three `value_embeds` tables. No other GPT-2-specific tables exist in #52.
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the `TRAINING SECTION`. Untimed kernel warmup (whose weight, YaRN, and optimizer state updates are reset to `initial_state` before step 0) and validation stay outside the clock.
4. Saving: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone SWE-PreTrain scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`, `bos_id = 128000`) transcribing `GPT.forward` in eval mode with right-padded per-segment causal `F.scaled_dot_product_attention` (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, keeping SDPA shape/strides/backend invariant to future `BOS`/`EOS` tokens), exact parameter dtypes (`bf16` embeddings/linears, `fp32` QKVO/MLP/scalars), partial key offset on layers `(3, 10)`, and row-chunked `NC.chunked_logits` (`out[0][None]` for batch 1).
6. Compatibility fixes (`torch 2.10.0+cu128`, `triton 3.6.0`, offline H100):
   - Uses `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface` (`kernels 0.19` requires an explicit version, and `kernels-community/flash-attn3` v1 is cached offline for `torch 2.10.0+cu128`).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0.
   - Slabs `lm_head + softcap + cross_entropy` in 16,384-token slices (mathematically identical sum of per-token losses) so `[T, 128256]` never exceeds `2^31 - 1` elements (`16384 * 128256 = 2.10e9 < 2^31`) or OOMs 80 GB HBM at `T = 65,536` / eval.
   - Caps untimed validation kernel-warmup iterations to 4 steps (`min(4, val_steps)`).
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 2,000 steps: `706.0M < 2.07B` train tokens).
8. 32K context lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len = 32768` (was `2048`).
   - All attention windows (`ws_schedule`, `ws_final`, `ws_validate_post_yarn_ext`, and both `ws_short` and `ws_long` in `get_ws`) are fixed at `256 * 128 = 32,768` tokens from step 0. Partial key offset (`key_shift`) stays on layers `3` and `10` (`[i in (3, 10) ...]`), matching the recipe's long-window layers.
   - `Yarn.reset()` keeps RoPE base `1024` and half-truncated dims (`head_dim // 4`) and immediately applies `self.apply(3, 256)` so YaRN is fixed at 32,768 tokens from step 0 with no window transitions. `GPT.max_seq_len` is `65,536` to cover 2 packed 32K sequences per GPU in stage 2.
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at session starts) and greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
   - Tokens per optimizer step (`sequences_per_gpu * 32,768 * 8`, rounded to whole 32K sequences per GPU, at least 1 per GPU):
     - Stage 0 (654 steps): `131,072 -> 262,144` tokens/step (`0.5 -> 1` seq/GPU, `+100%`).
     - Stage 1 (653 steps): `262,144 -> 262,144` tokens/step (`1.0 -> 1` seq/GPU, `0%`).
     - Stage 2 + extension (653 + 40 = 693 steps): `393,216 -> 524,288` tokens/step (`1.5 -> 2` seq/GPU, `+33.3%`).
     - Total tokens over 2,000 steps: `529,399,808 -> 705,953,792` (`+33.35%`). `val_batch_size` is `32,768 * 8 = 262,144` (40 steps for the same `10,485,760` val tokens).
   - Scoring: `model.py` sets `CONTEXT = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): keeps each step's detached training loss tensor (nats/token) on GPU alongside `clock.steps()` and `clock.total()`, averages the curve across all 8 ranks with one `dist.all_reduce` after the clocked loop ends, and writes all 2,000 points on rank 0 to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
