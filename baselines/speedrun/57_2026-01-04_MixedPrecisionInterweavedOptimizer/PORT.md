# Speedrun #57: 2026-01-04_MixedPrecisionInterweavedOptimizer (1.878 min), SWE-PreTrain port (32K lock)

- Record: Bfloat16 attn/mlp weights, mixed precision Muon, interweave Adam/Muon, finer-grain Adam beta (`2026-01-04_MixedPrecisionInterweavedOptimizer`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #57 (1.878 minutes)
- Date: 2026-01-04 (`01/04/26`)
- Contributors: @classiclarryd, feat. @YouJiacheng, @ChrisJMcCormick
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/13badcf (commit `13badcf`, `records/track_1_short/2026-01-04_MixedPrecisionInterweavedOptimizer/41f606b6-1b9c-46a3-b46e-2beff1521d18.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #190, commit `13badcf` ("New Record: Mixed Precision
  Interweaved Optimizer (-1.0s) (#190)"), by `classiclarryd`, feat. `YouJiacheng` and `ChrisJMcCormick`.
- Record log:
  `records/track_1_short/2026-01-04_MixedPrecisionInterweavedOptimizer/41f606b6-1b9c-46a3-b46e-2beff1521d18.txt`.
  `orig_train.py` is the exact 1,871-line `train_gpt.py` printed at the top of that log (byte-identical to `train_gpt.py`
  at `13badcf`); `orig_run.sh` is `run.sh` at `13badcf` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251210+cu126`, Triton `3.6.0`, 1,840 steps (1,800 scheduled + 40 extension) in
  112.767 s (1.879 min; README table 1.878 min), final val loss 3.2763, peak memory 28,507 MiB.
- Recipe: 11 layers (skipping attention at layer 6; gated skip `3 -> 6`; backout at layer 7), 6 heads of 128, model dim
  768, `bf16` attention/MLP weights with `uint16` mantissa tracking in `NorMuon` for `fp32`-equivalent updates,
  interweaved `DistAdam` + `NorMuon` step (`step_p1/p2/p3`), per-label `Adam` betas with cautious weight decay, weight
  tying between `embed` and `lm_head` split at step `1,201` (`2/3` of scheduled steps), multi-token prediction (`MTP`
  schedule `[1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1]`), partial key offset on layers `(3, 10)`, gated value embeddings
  (`ve_gate_bank`) and attention gates (`attn_gate_bank`), FP8 `lm_head`, asymmetric logit rescale + softcap
  `23 * sigmoid((logits + 5) / 7.5)`.
- Expected step count here: 1,840 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256, 256, 256)`, `ws_final = 256`,
  `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`). Partial key offset stays
  on layers `(3, 10)` (`key_offset = [i in (3, 10) ...]`, which in the original was `[b == long_bm for b in bm_sizes]`
  before both windows became 32,768).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
  (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
  giving `attn_scale = 0.18898`). `GPT.max_seq_len` is `65,536` (`max(train_bs, val_bs) // 8`) so the RoPE buffer covers
  2-sequence per-GPU batches in stage 2. `TrainingManager.get_transition_steps()` checks batch-size, MTP-length and
  extension transitions (`[600, 1200, 1800]`) so warmup still pre-compiles all 12 transition steps (`[0, 1, 2, 599, 600,
  601, 1199, 1200, 1201, 1799, 1800, 1801]`) outside the clock even though `ws` is constant.
- Data chunking and BOS-aligned packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at most 32,768 tokens via `NC.load_chunk_offsets` (BOS 128000 only at session starts). When `align_to_bos=True`, `_swe_pretrain_data_generator` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks: every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary (`<= 32,768`), and `idx` advances unconditionally on every loop iteration (matching `BOSFinder`'s exact `(start, end)` token ranges on the chunk stream, including `+1` target lookahead and rank-tail truncation).
- Tokens per optimizer step: the original `train_bs_schedule` is `(8*2048*8, 16*2048*8, 24*2048*8) = (131,072, 262,144,
  393,216)` (`0.5, 1.0, 1.5 x 32,768` per GPU) with extension `393,216`. Rounded to whole 32,768-token sequences per
  GPU, at least 1 per GPU (`(1, 1, 2)` sequences/GPU), `train_bs_schedule` becomes `(262,144, 262,144, 524,288)` (+100%
  in stage 0, 0% in stage 1, +33.3% in stage 2) and `train_bs_extension` becomes `524,288` (+33.3%). Total tokens over
  1,840 steps (600 + 600 + 600 + 40) change from 487.6M to 650.1M (+33.3%). `val_batch_size` is `32,768 * 8 = 262,144`
  (1 x 32K sequence/GPU, avoiding a 67 GiB bf16 logit allocation per GPU).
- Scoring: `model.py` sets `context = 32768`.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`, BOS-aligned `<= 32,768` chunk batching via `NC.load_chunk_offsets` when `align_to_bos=True`, contiguous slicing when `align_to_bos=False`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step
   on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #57.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and `training_manager.reset`
   restores all model, YaRN, `split_embed` and optimizer states before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`
   (recording `split_embed` in `config.json`).
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using right-padded
   per-document causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS`
   document boundaries without token-dependent backend switching), out-of-place `k[:, :-1]` copy for partial key offset,
   `NC.chunked_logits` for row-chunked `lm_head` + `23 * sigmoid((logits + 5) / 7.5)` rescale/softcap cast to `fp32`,
   `split_embed` flag, and exact `bf16`/`fp32` parameter dtypes.
6. Compatibility fixes: replaces `get_kernel('varunneal/flash-attention-3')` with
   `get_kernel("kernels-community/flash-attn3", version=1)` (`kernels 0.19.1` requires an explicit `version=` or
   `revision=`; cached for `torch 2.10+cu128` offline), and uses `.get("LOCAL_RANK", 0)` fallback for the startup dummy
   `.backward()`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps chunk index `idx` (train) / token offset `pos` (eval) to 0 at epoch end (not reached in 1,840 steps: 650.1M < 2.07B
   train tokens).
8. 32K lock: `train_max_seq_len = 32768`, all attention windows and YaRN fixed at 32,768 from step 0,
   partial key offset kept on layers `(3, 10)`, BOS-aligned <=32,768 session chunk batching, `train_bs_schedule =
   (262144, 262144, 524288)` and `train_bs_extension = 524288` (+33.3% total tokens), and `model.py` `context = 32768`
   (details in the section above).
9. Training-loss log: each rank records its detached per-token training loss on GPU (normalized by the
   effective MTP token weight `sum_k (T - k) * mtp_weights[k]`, which equals `T` when `n_predict == 1`, giving nats/token
   without step-transition jumps) and `clock.total()` after `clock.stop()` on every step; after the training loop ends,
   losses are averaged across all 8 ranks via `dist.all_reduce` and rank 0 writes all 1,840 steps to
   `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
