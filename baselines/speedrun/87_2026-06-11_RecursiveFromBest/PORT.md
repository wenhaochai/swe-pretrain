# Speedrun #87: 2026-06-11_RecursiveFromBest, SWE-PreTrain 32K port

- Record: Faster Implementation of Relu^2 Kernel (`2026-06-11_RecursiveFromBest`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #87 (1.256 minutes)
- Date: 2026-06-11 (`06/11/26`)
- Contributors: @cong_ml and AI System Recursive
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/afcd854 (commit `afcd854`, `records/track_1_short/2026-06-11_RecursiveFromBest/this_pr/00088a48-30a3-4ebd-9768-6061011337f4.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `afcd854` ("Track 1 recursive from-best submission (#322)"), PR #322, by @cong_ml and AI System Recursive.
- Record log: `records/track_1_short/2026-06-11_RecursiveFromBest/this_pr/00088a48-30a3-4ebd-9768-6061011337f4.txt`. `orig_train.py` (2,286 lines) and `orig_triton_kernels.py` (1,015 lines) are extracted verbatim from the top of that record log (the exact code that ran the 13 Modal record runs; commit `410c0d7` later merged only the ReLU^2 kernel portion into `train_gpt.py`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1,398 steps (1,387 scheduled + 11 extension; `split_embed_stage = None` so `embed` and `lm_head` stay tied throughout), 77.933 s training time in `00088a48` (`77.34 s` mean across 13 runs on 8xH100; `1.256 min` README record; val CE 3.2791 in `00088a48`, 3.27893 mean).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, paired-head attention on layers `[0, 5]` (reduced from `[0, 2, 5, 9]`), static learnable XSA on layers `{1, 3, 4, 7, 8, 10}`, MUDD dynamic dense skip connections at layer 10 and post-loop, FP8 QKV and O attention projections in the training forward pass (`fp8_linear_fn`), leaner fused ReLU^2 Triton MLP kernel (`post = relu(pre)^2`, reconstructing `sqrt(post)` in backward), annealed Langevin exploration noise in NorMuon, cautious Adam on bigram and value-embedding banks, sign-trick bigram embedding (`15 * vocab_size`, `bigram_dim = 192`), stage durations `(0.36, 0.32, 0.32)`, `cooldown_frac = 0.60`, FP8 `lm_head` with CUDA C++ `ce_fwd_bwd_kernel`.
- Expected step count here: 1,398 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after step 1,398 on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`), and `TrainingManager.lazy_embed_row_mask` is sized to `128256` (was `50304`).
   - `Hyperparameters.bigram_vocab_size` resized proportionally from `50304 * 15` (`754,560`) to `128256 * 15` (`1,923,840`, 240,480 rows/rank across 8 GPUs, `bigram_dim = 192`).
   - `triton_kernels.py`: `CE_KERNEL_VOCAB_SIZE` resized from `50304` to `128256`.
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section (1,398 clocked steps). Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt` (including `bigram_sign_table`), `config.json` (architecture, bigram config, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), matching `paired_head_layers = [0, 5]`, static `xsa_alphas` on `{1, 3, 4, 7, 8, 10}`, partial key offset on `[3, 10]`, MUDD skip connections at layer 10 and post-loop, in-place pre-layer-0 sign-trick bigram injection, right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), bf16 `relu(x @ W1^T)^2 @ W2`, and row-chunked `lm_head + softcap` via `swe_pretrain_common.chunked_logits` (with zero-copy `[None]` batch view for `B = 1`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`), no change of the algorithm.
   - Replaces `get_kernel('varunneal/flash-attention-3')` with `get_kernel('kernels-community/flash-attn3', version=1)` per `docs/PORTING_32K.md` (offline HF cache for `torch 2.10.0+cu128`).
   - `triton_kernels.py`: disables the 250.5 KB shared-memory sigmoid cache (`> 227 KB` H100 per-block cap) and recomputes the identical bf16 sigmoid value from `logits`, uses `int64_t` row offsets, resolves `CUDA_HOME` / `/usr/local/cuda-12.8/include`, and drops unused `logits` from `save_for_backward`.
   - In `GPT.forward` eval mode, `lm_head + softcap + F.cross_entropy` runs in 8,192-row slabs so `[262144, 128256]` fp32 logits are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`); 1,398 steps consume 485.75M of 2.07B train tokens (~0.23 epochs).
8. 32K lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all stages (was `896 -> 2048 -> 2048 -> 2048`); `TRAIN_MAX_NUM_DOCS[65536] = 128`.
   - Sessions `> 32,768` tokens are split via `offsets.npy` into consecutive `<= 32,768` chunks (BOS only at actual session starts) and fed through the recipe's `Shard.next_batch` verbatim (every sequence starts at a chunk start and `cu_seqlens` marks every chunk boundary).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (`65536` interleaved positions on paired-head layers `[0, 5]`). Partial key offset stays on layers `[3, 10]`.
   - `Yarn.reset()` keeps base `1024` and half-truncated dims and applies `self.apply(384, 32768)` at step 0 with no window transitions.
   - Tokens per optimizer step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU; stage durations `0.36, 0.32, 0.32`):
     - Stage 0 (steps 0..499, 499 steps): `131,072 -> 262,144` (0.5 -> 1 seq/GPU, **2.00x**, +131,072).
     - Stage 1 (steps 499..943, 444 steps): `262,144 -> 262,144` (1.0 -> 1 seq/GPU, **1.00x**, unchanged).
     - Stage 2 (steps 943..1387, 444 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Extension (steps 1387..1398, 11 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Total across 1,398 steps: `360,710,144 -> 485,752,832` tokens (**1.3467x**, +34.67%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each clocked step records its detached GPU training loss (nats/token) and `clock.total()` after `clock.stop()`; after the training loop ends, losses are all-reduced (`AVG` across 8 ranks) and rank 0 writes all 1,398 steps to `<out>/train_curve.jsonl` via `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
