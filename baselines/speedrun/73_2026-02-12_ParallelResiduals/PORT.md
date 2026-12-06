# Speedrun #73: 2026-02-12_ParallelResiduals, SWE-PreTrain 32K port

- Record: Partitioned Hyperconnections (`2026-02-12_ParallelResiduals`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #73 (1.485 minutes)
- Date: 2026-02-12 (`02/12/26`)
- Contributors: @sisovicm
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/699e93c (commit `699e93c`, `records/track_1_short/2026-02-12_ParallelResiduals/451050db-d471-49db-b19b-be824bb896d0.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `699e93c` ("[New Record] Parallel Residuals (-45 steps, -0.85s) (#230)"), PR #230, by @sisovicm.
- Record log: `records/track_1_short/2026-02-12_ParallelResiduals/451050db-d471-49db-b19b-be824bb896d0.txt`. Both `orig_train.py` (1877 lines) and `orig_triton_kernels.py` (566 lines) are extracted verbatim from the top of that record log (the log was recorded on Feb 12 before PR #221's sparse bigram communication rebase in `699e93c`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1510 steps (1470 scheduled + 40 extension), 91.340 s training time (1.485 min record; val CE 3.2792 in this log).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, 2-lane partitioned hyperconnections starting at layer 7 (`parallel_start = 7`, `w_post` per sublayer/lane, `lane0` for attention and `lane1` for MLP, averaged `(lane0 + lane1) * 0.5` before layer-7 backout), GPU bigram hash (`5 * vocab_size`), fused `5 * vocab_size` value embeddings on layers `[0, 1, 8, 9, 10]`, paired-head attention on layers `[0, 2, 5, 9]`, NorMuon + Adam (`cooldown_frac = 0.60`, `lm_head` and `embed` untied at step 981), FP8 `lm_head` fused into `FusedSoftcappedCrossEntropy`, fused Triton ReLU^2 MLP.
- Expected step count here: 1510 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`), preserving the recipe's `5 * vocab_size` ratio and 8-GPU sharding divisibility (`80,160` rows/rank).
   - `triton_kernels.py` is unchanged (its Triton CE kernel takes `n_cols` dynamically from `logits.shape` and already uses `int64` row pointers).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including `compute_bigram_hash` matching `GPT._compute_bigram_hash` (`(x[0], x[1])` at position 1), the 2-lane partitioned hyperconnections from layer 7 onward, right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), plain bf16 `relu(x @ W1^T)^2 @ W2`, `NC.chunked_logits` for softcapped logits, and `ids[0][None]` on batch-1 windows (`docs/PORTING_32K.md`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`).
   - FA3 loaded via `get_kernel("kernels-community/flash-attn3", version=1)` (cached offline build for `torch 2.10+cu128` on H100) in place of unversioned `get_kernel("varunneal/flash-attention-3")`.
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 8,192 rows so `[262144, 128256]` fp32 logits (134.5 GB per GPU, `> 2^31` elements) are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1510 steps consume 534.77M of 2.07B train tokens (~0.26 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` (was `2048`).
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..489): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.0x).
     - Stage 1 (steps 490..979): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.0x).
     - Stage 2 & extension (steps 980..1509): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.3%).
     - Total tokens over 1510 steps: `401,080,320 -> 534,773,760` (+33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`train.py`, `docs/PORTING_32K.md`).
   - Records each step's detached GPU MTP training loss normalized by total MTP prediction weight (nats per token) and `clock.total()` right after `clock.stop()` (zero host sync inside the clocked loop); after the training loop ends, averages the vector across all 8 ranks via `dist.all_reduce` and writes all 1510 steps to `<out>/train_curve.jsonl` on rank 0 via `swe_pretrain_common.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
