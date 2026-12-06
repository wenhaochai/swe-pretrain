# Speedrun #84: 2026-05-19_FP8MLPUpProj, SWE-PreTrain 32K port

- Record: [FP8 on MLP up-projection forward pass]() (`2026-05-19_FP8MLPUpProj`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #84 (1.320 minutes)
- Date: 2026-05-21 (`05/21/26`)
- Contributors: @sisovicm
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/fc32155 (commit `fc32155`, `records/track_1_short/2026-05-19_FP8MLPUpProj/this_record/008bb79d-d5bc-4205-bd4e-5e4ae82e658c.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `fc32155` ("Record: Track 1 (-0.5s) - FP8 MLP Up Projection Forward (#306)"), PR #306, by @sisovicm.
- Record log: `records/track_1_short/2026-05-19_FP8MLPUpProj/this_record/008bb79d-d5bc-4205-bd4e-5e4ae82e658c.txt`. `orig_train.py` (2,053 lines) and `orig_triton_kernels.py` (1,036 lines) are extracted verbatim from the top of that record log (recorded before later rebases). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1,485 steps (1,445 scheduled + 40 extension; `embed`/`lm_head` untied at step 963), 83.855 s training time in log (`1.320 min` README record; val CE 3.2802 in this log).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, FP8 `e4m3fn` MLP up-projection (`c_fc`) forward pass (`quantize_weights_fp8` after each optimizer step) with fused Triton `relu(x @ W1^T)^2`, per-head-pair `qk_bank` `(64, 256, 768)` and `vo_bank` `(24, 768, 768)`, paired-head attention on layers `[0, 2, 5, 9]`, single saved-activation backout at layer 7, 3->6 skip gate, smear gate, `5 * vocab_size` value embeddings on layers `[1, 2, 8, 9, 10]`, hashed bigram embedding (`5 * vocab_size`, dim 768) with sparse all-to-all gradient comms, NorMuon + Adam (`cooldown_frac = 0.60`), FP8 `lm_head` with CUDA C++ `ce_fwd_bwd_kernel` and multi-token prediction.
- Expected step count here: 1,485 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after step 1,485 on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized proportionally from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`, 80,160 rows/rank across 8 GPUs).
   - `triton_kernels.py`: `CE_KERNEL_VOCAB_SIZE` resized from `50304` to `128256`.
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section (1,485 clocked steps). Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including paired-head RoPE and interleaving on `[0, 2, 5, 9]`, partial key offset on `[3, 10]`, single saved-activation backout at layer 7, right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), bf16 `relu(x @ W1^T)^2 @ W2`, and row-chunked `lm_head + softcap` via `swe_pretrain_common.chunked_logits` (with zero-copy `[None]` batch view for `B = 1`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`), no change of the algorithm.
   - `get_kernel('kernels-community/flash-attn3', version=1)` specifies `version=1` for `kernels 0.19` with the offline HF cache.
   - `triton_kernels.py`: at `VOCAB_SIZE = 128256`, a bf16 shared-memory sigmoid row (`250.5 KB`) exceeds H100's 227 KB per-block limit; when `VOCAB_SIZE * 2 > 227 KB`, `CE_SMEM` is disabled and the kernel recomputes the identical bf16 sigmoid value from `logits`, with `int64_t` row offsets (`65536 * 128256 > 2^32`), `CUDA_HOME` / `/usr/local/cuda-12.8/include` header lookup, and the unused 16.8 GB `logits` tensor dropped from `save_for_backward`.
   - In `GPT.forward` eval mode, `lm_head + softcap + F.cross_entropy` runs in 8,192-row slabs so `[262144, 128256]` fp32 logits (134.5 GB per GPU) are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`); 1,485 steps consume 526.12M of 2.07B train tokens (~0.25 epochs).
8. 32K lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all stages (was `896 -> 2048 -> 2048 -> 2048`); `TRAIN_MAX_NUM_DOCS[65536] = 128`.
   - Sessions `> 32,768` tokens are split via `offsets.npy` into consecutive `<= 32,768` chunks (BOS only at actual session starts) and fed through the recipe's `Shard.next_batch` verbatim (every sequence starts at a chunk start and `cu_seqlens` marks every chunk boundary).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (`65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset stays on layers `[3, 10]`.
   - `Yarn.reset()` keeps base `1024` and half-truncated dims and applies `self.apply(384, 32768)` at step 0 with no window transitions.
   - Tokens per optimizer step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..482, 482 steps): `131,072 -> 262,144` (0.5 -> 1 seq/GPU, **2.00x**, +131,072).
     - Stage 1 (steps 482..963, 481 steps): `262,144 -> 262,144` (1.0 -> 1 seq/GPU, **1.00x**, unchanged).
     - Stage 2 (steps 963..1445, 482 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Extension (steps 1445..1485, 40 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Total across 1,485 steps: `394,526,720 -> 526,123,008` tokens (**1.3336x**, +33.36%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each clocked step records its detached GPU training loss (nats/token) and `clock.total()` after `clock.stop()`; after the training loop ends, losses are all-reduced (`AVG` across 8 ranks) and rank 0 writes all 1,485 steps to `<out>/train_curve.jsonl` via `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
