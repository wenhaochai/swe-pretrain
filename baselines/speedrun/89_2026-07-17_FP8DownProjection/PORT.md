# Speedrun #89: 2026-07-17_FP8DownProjection, SWE-PreTrain 32K port

- Record: MLP down projection in FP8 with efficient delayed scaling metric (`2026-07-17_FP8DownProjection`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #89 (1.23 minutes)
- Date: 2026-07-17 (`07/17/26`)
- Contributors: @Mister-dev-oss, @CerovazS, @MarioPaerle, @GabrieleCirillo, @crisostomi
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/57a65f1 (commit `57a65f1`, `records/track_1_short/2026-07-17_FP8DownProjection/this_pr/11cb620c-daaf-4e85-83fc-258a5eb7ba09.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `57a65f1` ("Track 1: Add FP8 MLP down projection (-0.8s) (#342)", followed by merge-fixup commits `91955ec` and `75d6867`), PR #342, by @Mister-dev-oss, @CerovazS, @MarioPaerle, @GabrieleCirillo, @crisostomi.
- Record log: `records/track_1_short/2026-07-17_FP8DownProjection/this_pr/11cb620c-daaf-4e85-83fc-258a5eb7ba09.txt`. Both `orig_train.py` (2243 lines) and `orig_triton_kernels.py` (1242 lines) are extracted verbatim from the top of that record log (the Jul 17 record run was executed on PR #342 prior to rebasing onto PR #315 / PR #337 in `57a65f1`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1390 steps (1380 scheduled + 10 extension), 79.532 s training time (1.23 min record; 79.685 s mean across 13 runs, val CE 3.2775 in this log / 3.2784 mean).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, FP8 MLP up-projection AND FP8 MLP down-projection forward (`torch._scaled_mm` with delayed activation/weight scales from `reduce_mlp_activation_scales` and `quantize_transpose_mlp_down_weights`; BF16 MLP backward), learnable XSA on non-paired attention layers `{1, 3, 4, 7, 8, 10}`, sign-trick 192-dim bigram hash embedding (`15 * vocab_size` rows, `8192 x 192` random `+-1` sign table), MUDD (`mudd_w1/w2/b2`), paired-head Muon QK groups, shifted value embeddings on layers `[1, 2, 8, 9, 10]`, sparse bigram gradient all-to-all, fused CUDA C++ forward+backward softcapped MTP CE (`torch.cuda._compile_kernel`).
- Expected step count here: 1390 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init, before `bigram_sign_table` creation).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing). `run_evals` stays `False`.
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 15` (`754,560`) to `128256 * 15` (`1,923,840`, width `bigram_dim = 192`), preserving the recipe's `15 * vocab_size` ratio and 8-GPU sparse sharding divisibility (`240,480` rows/rank; 0.74 GB bf16 total, all-gathered onto every rank on Adam steps).
   - `triton_kernels.CE_KERNEL_VOCAB_SIZE = 128256` (was `50304`).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step (including `model.quantize_mlp_fp8`, which refreshes the FP8 MLP weights used by the next forward pass and is inside the record's own timer). Compile/kernel warmup (whose weight, optimizer, and FP8 buffer updates are reset before `t0`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt` (including persistent buffer `bigram_sign_table`), `config.json` (architecture, `bigram_dim`, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`, where `use_mlp_fp8` is `False` in the original recipe too): learnable XSA, sign-trick 192-dim bigram embedding, MUDD blocks, right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), plain bf16 `relu(x @ W1^T)^2 @ W2`, `NC.chunked_logits` for softcapped logits, and `ids[0][None]` on batch-1 windows (`docs/PORTING_32K.md`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`), no change to the algorithm.
   - `ce_fwd_bwd_kernel` (`triton_kernels.py`): H100 blocks allow at most 227 KB of dynamic shared memory, while caching a 128,256-column bf16 row needs 250.5 KB (`128256 * 2 B`). Guarded with `constexpr bool CE_SMEM = VOCAB_SIZE * 2 <= 227 * 1024;` to recompute the bf16 sigmoid value from the logit row with the identical expression when `CE_SMEM` is false.
   - `ce_fwd_bwd_kernel` (`triton_kernels.py`): 64-bit `(int64_t)VOCAB_SIZE * blockIdx.x` row offsets.
   - `CUDA_INCLUDE_DIRS` (`triton_kernels.py`): consults `$CUDA_HOME/include` with fallback `/usr/local/cuda/include` for NVRTC headers.
   - `FusedSoftcappedCrossEntropy` (`triton_kernels.py`): drops unused `logits` (`16.81 GB` at `65536 x 128256`) from `ctx.save_for_backward`.
   - Eval CE slabbing (`train.py`): `GPT.forward` with `not self.training` computes `lm_head + softcap + F.cross_entropy` in slabs of 8,192 rows instead of materializing `[262144, 128256]` fp32 logits (134.5 GB).
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1390 steps consume 487.59M of 2.07B train tokens (~0.24 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all `TRAINING_STAGES` (was `896 -> 2048 -> 2048 -> 2048`), plus `65536: 128` in `TRAIN_MAX_NUM_DOCS`.
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..459): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.0x).
     - Stage 1 (steps 460..919): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.0x).
     - Stage 2 & extension (steps 920..1389): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.3%).
     - Total tokens over 1390 steps: `365,690,880 -> 487,587,840` (+33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`train.py`, `docs/PORTING_32K.md`).
   - Records each step's detached GPU MTP training loss normalized by total MTP prediction weight (nats per token) and `clock.total()` right after `clock.stop()` (zero host sync inside the clocked loop); after the training loop ends, averages the vector across all 8 ranks via `dist.all_reduce` and writes all 1390 steps to `<out>/train_curve.jsonl` on rank 0 via `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
