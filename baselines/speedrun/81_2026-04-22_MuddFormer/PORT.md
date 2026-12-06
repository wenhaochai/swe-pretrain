# Speedrun #81: 2026-04-22_MuddFormer, SWE-PreTrain 32K port

- Record: MUDD Skip Connections (`2026-04-22_MuddFormer`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #81 (1.363 minutes)
- Date: 2026-04-22 (`04/22/26`)
- Contributors: @Lisennlp
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/0d28c5a (commit `0d28c5a`, `records/track_1_short/2026-04-22_MuddFormer/this_pr_v3`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `0d28c5a` ("New record: MUDDFormer connections (-65 steps, -2.6s) (#259)"), PR #259, by @Lisennlp.
- Record log: `records/track_1_short/2026-04-22_MuddFormer/this_pr_v3/s1415v6_59432916-735d-4ad7-ac86-5063b97c1e4f.txt`. Both `orig_train.py` (2224 lines) and `orig_triton_kernels.py` (1006 lines) are extracted verbatim from the top of that record log (`orig_triton_kernels.py` matches `0d28c5a` modulo trailing newline; `orig_train.py` differs from `0d28c5a` only in one blank comment line). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1415 steps (1405 scheduled + 10 extension), 81.928 s training time (1.363 min record mean: 81.915 s across 10 runs, val CE 3.2776 in this log / 3.2780 mean).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, MUDD v3 connections on layers 9 and 10 (layer 9 produces `v_mudd`, residual mix, layer-10 VE gate, and 6 dynamic layer-10 residual/post/x0/bigram gates; post-loop MUDD mixes `{x0, h7, h9, ve[1], skip_connection}` with legacy backout absorbed into `dense_bs[1, 1, 1] = -4.34`), single saved layer-7 activation feeding layers 8-10 attention, paired-head Muon QK groups (`qk_bank`, `vo_bank`), shifted value embeddings on layers `[1, 2, 8, 9, 10]`, sparse bigram gradient all-to-all (`5 * vocab_size`), fused CUDA C++ forward+backward softcapped MTP CE (`torch.cuda._compile_kernel`).
- Expected step count here: 1415 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing). `run_evals` stays `False`.
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`), preserving the recipe's `5 * vocab_size` ratio and 8-GPU sparse sharding divisibility (`80,160` rows/rank; all-gathered onto every rank on Adam steps).
   - `triton_kernels.CE_KERNEL_VOCAB_SIZE = 128256` (was `50304`).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including MUDD v3 dynamic gates and post-loop residual mix, right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), plain bf16 `relu(x @ W1^T)^2 @ W2`, `NC.chunked_logits` for softcapped logits, and `ids[0][None]` on batch-1 windows (`docs/PORTING_32K.md`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`), no change to the algorithm.
   - FA3 loaded via `get_kernel("kernels-community/flash-attn3", version=1)` (cached offline build for `torch 2.10+cu128` on H100) in place of unversioned `get_kernel("varunneal/flash-attention-3")`.
   - `ce_fwd_bwd_kernel` (`triton_kernels.py`): H100 blocks allow at most 227 KB of dynamic shared memory, while caching a 128,256-column bf16 row needs 250.5 KB (`128256 * 2 B`). Guarded with `constexpr bool CE_SMEM = VOCAB_SIZE * 2 <= 227 * 1024;` to recompute the bf16 sigmoid value from the logit row with the identical expression when `CE_SMEM` is false (matching the #92 port).
   - `ce_fwd_bwd_kernel` (`triton_kernels.py`): 64-bit `(int64_t)VOCAB_SIZE * blockIdx.x` row offsets (`n_rows * 128256` exceeds 32-bit `INT_MAX` at 16,745 rows and `UINT_MAX` at 33,490 rows).
   - `CUDA_INCLUDE_DIRS` (`triton_kernels.py`): consults `$CUDA_HOME/include` with fallback `/usr/local/cuda/include` for NVRTC headers.
   - `FusedSoftcappedCrossEntropy` (`triton_kernels.py`): drops unused `logits` (`16.81 GB` at `65536 x 128256`) from `ctx.save_for_backward` (`ce_fwd_bwd` already writes `grad_input` during `forward`).
   - Eval CE slabbing (`train.py`): `GPT.forward` with `not self.training` computes `lm_head + softcap + F.cross_entropy` in slabs of 8,192 rows instead of materializing `[262144, 128256]` fp32 logits (134.5 GB).
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1415 steps consume 496.24M of 2.07B train tokens (~0.24 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all `TRAINING_STAGES` (was `896 -> 2048 -> 2048 -> 2048`), plus `65536: 128` in `TRAIN_MAX_NUM_DOCS`.
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..467): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.0x).
     - Stage 1 (steps 468..936): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.0x).
     - Stage 2 & extension (steps 937..1414): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.3%).
     - Total tokens over 1415 steps: `372,244,480 -> 496,238,592` (+33.31%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`train.py`, `docs/PORTING_32K.md`).
   - Records each step's detached GPU MTP training loss normalized by total MTP prediction weight (nats per token) and `clock.total()` right after `clock.stop()` (zero host sync inside the clocked loop); after the training loop ends, averages the vector across all 8 ranks via `dist.all_reduce` and writes all 1415 steps to `<out>/train_curve.jsonl` on rank 0 via `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
