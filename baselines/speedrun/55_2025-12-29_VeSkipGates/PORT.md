# Speedrun #55: 2025-12-29_VeSkipGates (1.918 min), SWE-PreTrain 32K port

- Record: Gates on value embeds and skip connection (`2025-12-29_VeSkipGates`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #55 (1.918 minutes)
- Date: 2025-12-29 (`12/29/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/5a0486a (commit `5a0486a`, `records/track_1_short/2025-12-29_VeSkipGates/2851d7dc-d6a5-4e74-8623-57031425db16.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #186, commit `5a0486a` ("ve_and_skip_gates (#186)"), by `@classiclarryd`.
- Record log: `records/track_1_short/2025-12-29_VeSkipGates/2851d7dc-d6a5-4e74-8623-57031425db16.txt`. `orig_train.py` is the exact 1,780-line `train_gpt.py` embedded at the top of that log; `orig_run.sh` is `run.sh` at `5a0486a` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251210+cu126`, Triton `3.6.0`, 1,845 steps (`1,805` scheduled + `40` extension) in `114.369 s` (`1.906 min`; 7-run record mean `114.383 s` / README `1.918 min`), final val loss `3.2800`, peak memory `29,405 MiB`.
- Recipe: builds on #54 by adding per-head `value_embed_gate` (`2 * sigmoid(CastedLinear(12, 6)(x[..., :12]))`, optimized in `NorMuon` alongside `attn_gate`, group sizes `[15, 16, 16]`) on layers `[0, 1, 8, 9, 10]`, `skip_gate` (`2 * sigmoid(CastedLinear(12, 1)(x0[..., :12]))`, `lr_mul = 0.05` in `DistAdam`) on the layer 3->6 skip connection, FP8 `lm_head` `w_s = 1.6 / 448` (was `1.5 / 448`), `wd_mul = 5` on `value_embeds` and `wd_mul = 150` on `embed` and `lm_head`, and 35 fewer scheduled steps (`split_step = ceil(2/3 * 1805) | 1 = 1205`).
- Expected step count here: 1,845 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`).
   - Streams `<data>/{train,dev}/{tokens.bin,offsets.npy}` via `swe_pretrain_common` (`uint32` Marin token IDs, `BOS_ID = 128000` in place of GPT-2's `50256`), greedily packing `<= 32,768` session chunks via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) when `align_to_bos=True` and reading contiguous 32K-chunked slices when `align_to_bos=False`. Builds no new files or shards.
   - Pads `cu_seqlens` to the recipe's own FA3 document-slot count, `next_multiple_of_n(num_tokens_local // 300, n=128)`: 128 slots at 1 x 32K sequence per GPU and 256 at 2 (stage 2 and extension). A packed 32K sequence holds at most 9 documents, so no boundary is dropped.
   - Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0` keeps the record's unseeded behavior; non-zero `--seed` seeds CPU and CUDA RNGs after `dist.init_process_group`).
   - Validation stays every 250 steps and on the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`). Sizes `lm_head`, `embed`, and the three `value_embeds` tables. No other GPT-2-specific tables exist in #55.
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the `TRAINING SECTION`. Untimed kernel warmup (whose weight, `split_embed`, YaRN, and optimizer state updates are reset via `training_manager.reset` before step 0) and validation stay outside the clock.
4. Saving: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` (including `split_embed` in `gpt_config`).
5. `model.py`: standalone SWE-PreTrain scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`, `bos_id = 128000`) transcribing `GPT.forward` in eval mode (including `value_embed_gate` on layers `[0, 1, 8, 9, 10]`, `skip_gate` on `x0`, and `23 * sigmoid((logits + 5) / 7.5)` softcap) with right-padded per-segment causal `F.scaled_dot_product_attention` (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, keeping SDPA shape/strides/backend invariant to future `BOS`/`EOS` tokens), exact parameter dtypes (`bf16` embeddings/linears, `fp32` QKVO/MLP/scalars), partial key offset on layers `(3, 10)`, and row-chunked `NC.chunked_logits` (`out[0][None]` for batch 1).
6. Compatibility fixes (`torch 2.10.0+cu128`, `triton 3.6.0`, offline H100):
   - Uses `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface` (`kernels 0.19` requires an explicit version, and `kernels-community/flash-attn3` v1 is cached offline for `torch 2.10.0+cu128`).
   - Slabs `lm_head + softcap + MTP/CE` in 16,384-token slices (mathematically identical sum of per-token MTP/CE losses) so `[T, 128256]` never exceeds `2^31 - 1` elements or OOMs 80 GB HBM.
   - Updates `TrainingManager.get_transition_steps()` to detect batch-size, MTP-length, and `split_step` transitions in addition to `ws_long` changes so all schedule shapes still compile during untimed warmup when `ws_long` is locked at 256.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,845 steps: `651.7M < 2.07B` train tokens).
8. 32K context lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len = 32768` (was `2048`).
   - All attention windows (`ws_schedule`, `ws_final`, `ws_validate_post_yarn_ext`, and both `ws_short` and `ws_long` in `get_ws`) are fixed at `256 * 128 = 32,768` tokens from step 0. Partial key offset (`key_offset`) stays on layers `3` and `10` (`[i in (3, 10) ...]`).
   - `Yarn.reset()` keeps RoPE base `1024` and half-truncated dims (`head_dim // 4`) and immediately applies `self.apply(3, 256)` so YaRN is fixed at 32,768 tokens from step 0. `GPT.max_seq_len` is `65,536`.
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at session starts) and greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
   - Tokens per optimizer step (`sequences_per_gpu * 32,768 * 8`, rounded to whole 32K sequences per GPU, at least 1 per GPU):
     - Stage 0 (602 steps): `131,072 -> 262,144` tokens/step (`0.5 -> 1` seq/GPU, `+100%`).
     - Stage 1 (602 steps): `262,144 -> 262,144` tokens/step (`1.0 -> 1` seq/GPU, `0%`).
     - Stage 2 + extension (601 + 40 = 641 steps): `393,216 -> 524,288` tokens/step (`1.5 -> 2` seq/GPU, `+33.3%`).
     - Total tokens over 1,845 steps: `488,767,488 -> 651,689,984` (`+33.33%`). `val_batch_size` is `32,768 * 8 = 262,144` (40 steps for the same `10,485,760` val tokens).
   - Scoring: `model.py` sets `CONTEXT = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): keeps each step's detached training loss tensor (nats/token) on GPU alongside `clock.steps()` and `clock.total()`, averages the curve across all 8 ranks with one `dist.all_reduce` after the clocked loop ends, and writes all 1,845 points on rank 0 to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
