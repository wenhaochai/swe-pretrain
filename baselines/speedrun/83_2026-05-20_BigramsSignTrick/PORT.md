# Speedrun #83: 2026-05-20_BigramsSignTrick, SWE-PreTrain 32K port

- Record: Sign Trick on Bigram Embed (`2026-05-20_BigramsSignTrick`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #83 (1.328 minutes)
- Date: 2026-05-20 (`05/20/26`)
- Contributors: @TrianX
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/2d21801 (commit `2d21801`, `records/track_1_short/2026-05-20_BigramsSignTrick/pr299/0cf91274-eda8-49cd-9a97-9369f730f271.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `2d21801` ("Track 1 (new record, -1.3s): sign-trick to better compress bigram embeddings (#299)"), PR #299, by @TrianX.
- Record log: `records/track_1_short/2026-05-20_BigramsSignTrick/pr299/0cf91274-eda8-49cd-9a97-9369f730f271.txt`. `orig_train.py` (2036 lines) and `orig_triton_kernels.py` (1007 lines, byte-identical to `2d21801`) are extracted verbatim from the top of that record log (recorded on WR #80 at 1480 steps before the MuddFormer/XSA rebase in `2d21801`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1480 steps (1440 scheduled + 40 extension; `embed`/`lm_head` untied at step 961), 84.237 s training time (1.328 min record; val CE 3.2763 in this log, 3.2792 mean across 20 runs).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, compressed bigram embedding with random sign trick (`bigram_vocab_size = 15 * vocab_size`, `bigram_dim = 192` injected into `x[..., :192]`, multiplied by `bigram_sign_table[(prev ^ curr) % 8192]` of shape `(8192, 192)`), per-head-pair `qk_bank` `(64, 256, 768)` and `vo_bank` `(24, 768, 768)`, single saved-activation backout at layer 7, 3->6 skip gate, smear gate, fused `5 * vocab_size` value embeddings on layers `[1, 2, 8, 9, 10]`, paired-head attention on layers `[0, 2, 5, 9]`, NorMuon + Adam (`cooldown_frac = 0.60`), FP8 `lm_head` with CUDA C++ `ce_fwd_bwd_kernel`.
- Expected step count here: 1480 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 15` (`754,560`) to `128256 * 15` (`1,923,840`), preserving the recipe's `15 * vocab_size` ratio and 8-GPU sharding divisibility (`240,480` rows/rank).
   - `bigram_dim = 192` and `bigram_sign_table` `(8192, 192)` are vocab-independent and kept unchanged; `bigram_sign_table` is a registered buffer on `GPT` so it is broadcast at init and saved in `model.pt`.
   - `triton_kernels.py`: `CE_KERNEL_VOCAB_SIZE` resized from `50304` to `128256`.
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including per-head-pair `qk_bank` / `vo_bank`, the `15 * vocab_size x 192` sign-modulated bigram embedding (`bigram_sign_table` restored from `model.pt`) with in-place pre-layer-0 `x / x0` bigram injection matching `train.py`, single saved-activation backout at layer 7 (`attn_in = x_backout` for layers 8..10), right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), plain bf16 `relu(x @ W1^T)^2 @ W2`, `NC.chunked_logits` row-chunked head + softcap, and `out[0][None]` view for batch 1. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`).
   - Uses `get_kernel('kernels-community/flash-attn3', version=1)` unchanged from the original script (cached offline for `torch 2.10.0+cu128`).
   - `triton_kernels.py`: `ce_fwd_bwd_kernel` caches a bf16 sigmoid row of size `VOCAB_SIZE * 2` bytes in dynamic shared memory; at `128256 * 2 = 250.5 KB` this exceeds the H100 per-block limit (`227 KB`). When `VOCAB_SIZE * 2 > 227 KB`, `CE_SMEM` is disabled and `ce_sig_at` / vector loads recompute the identical bf16 sigmoid value from `logits`, with `int64_t` row offsets (`65536 * 128256 > 2^32`), `CUDA_INCLUDE_DIRS` resolved from `CUDA_HOME` / `/usr/local/cuda-12.8/include`, and the unused `16.8 GB` `logits` tensor dropped from `save_for_backward`.
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 8,192 rows so `[262144, 128256]` fp32 logits (134.5 GB per GPU) are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1480 steps consume 524.29M of 2.07B train tokens (~0.25 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all stages (was `896 -> 2048 -> 2048 -> 2048`); `TRAIN_MAX_NUM_DOCS[65536] = 128` added for the 2-sequence/GPU stage.
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..479, 480 steps): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.00x).
     - Stage 1 (steps 480..959, 480 steps): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.00x).
     - Stage 2 (steps 960..1439, 480 steps): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, 1.33x).
     - Extension (steps 1440..1479, 40 steps): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, 1.33x).
     - Total tokens over 1480 steps: `393,216,000 -> 524,288,000` (1.3333x, +33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`, uses `NC.chunked_logits`, and returns `out[0][None]` for batch 1.
9. training-loss log (`docs/PORTING_32K.md`).
   - Each microbatch's detached scalar loss sum is kept on GPU during the step; after `clock.stop()`, `(clock.steps(), clock.total(), loss_nats_per_token)` is appended on GPU (dividing by the MTP-weighted target count `sum_k (T - k) * mtp_weights[k]`). After the clocked loop ends, the 1,480-step tensor is averaged across all 8 ranks (`dist.all_reduce(..., ReduceOp.AVG)`) and written on rank 0 to `<out>/train_curve.jsonl` via `NC.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
