# Speedrun #46: 2025-11-29_BatchSizeSchedule (2.203 min), SWE-PreTrain port (32K lock)

- Record: Batch size schedule (`2025-11-29_BatchSizeSchedule`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #46 (2.203 minutes)
- Date: 2025-11-29 (`11/29/25`)
- Contributors: @varunneal
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/25500ab (commit `25500ab`, `records/track_1_short/2025-11-29_BatchSizeSchedule/10e8f7c6-7175-4467-bdb0-a5de25d771a6.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #163, commit `25500ab` ("New Record: Batch size schedule
  (-2 seconds) (#163)"), by `varunneal`.
- Record log: `records/track_1_short/2025-11-29_BatchSizeSchedule/10e8f7c6-7175-4467-bdb0-a5de25d771a6.txt`.
  `orig_train.py` is the exact 1,514-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh` at
  `25500ab` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251204+cu126`, Triton `3.6.0`, 2,160 steps (2,120 scheduled + 40 extension) in
  132.194 s (2.203 min; 8-run mean 132.214 s, README table 2.203 min), final val loss 3.2780, peak memory 29,892 MiB.
- Recipe: builds on #45 (12 layers with layer 0 skipped, attention skipped at block 7, single `4 -> 7` skip, `[1.1, 0.0]`
  exponential residual init, 6 heads of 128, model dim 768, 1-position forward smear, backout at layer 8, `.12...012`
  value embeddings, sparse attention gate, YaRN half-truncated RoPE base 1024, FP8 `lm_head`, bf16 sum CE with
  `30 * sigmoid(logits / 7.5)` softcap), introducing a **3-stage batch size schedule**
  `(8*2048*8, 16*2048*8, 24*2048*8) = (131,072, 262,144, 393,216)` + `393,216` extension with **batch-scaled LR maxima**
  `(1.0, 1.51, 1.93)` (`(B / B_0)^0.6`), `cooldown_frac = 0.55`, `NorMuon` `lr = 0.023, wd = 1.2` cautious weight decay
  every step + hook-overlapped `DistAdam` `lr = 0.008` on odd steps over `2,120 + 40 = 2,160` steps.
- Expected step count here: 2,160 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256, 256, 256)`, `ws_final = 256`,
  `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes
  `(256, 256)`). `ws_schedule` keeps length 3 to match `len(ws_schedule) == len(bs_schedule)` in warmup.
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
  (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
  giving `attn_scale = 0.18898`). `GPT.max_seq_len` is `65,536` (`max(train_bs, val_bs) // 8`) so the RoPE buffer covers
  2-sequence per-GPU batches in stage 2 and extension steps.
- Data chunking and BOS-aligned packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at most 32,768 tokens via `NC.load_chunk_offsets` (BOS 128000 only at session starts). When `align_to_bos=True`, `_swe_pretrain_data_generator` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks: every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary (`<= 32,768`), and `idx` advances unconditionally on every loop iteration (matching `BOSFinder`'s exact `(start, end)` token ranges on the chunk stream, including `+1` target lookahead and rank-tail truncation).
- Tokens per optimizer step: the original `train_bs_schedule` is `(8*2048*8, 16*2048*8, 24*2048*8) = (131,072, 262,144,
  393,216)` (`0.5, 1.0, 1.5 x 32,768` per GPU) with extension `393,216` (`1.5 x 32,768` per GPU). Rounded to whole
  32,768-token sequences per GPU, at least 1 per GPU (`(1, 1, 2)` sequences/GPU), `train_bs_schedule` becomes
  `(262,144, 262,144, 524,288)` (+100% in stage 0, 0% in stage 1, +33.3% in stage 2) and `train_bs_extension` becomes
  `524,288` (+33.3%). Over 2,160 steps (707 + 707 + 706 + 40), total tokens change from 571.5M to 761.8M (+33.3%).
  `val_batch_size` is `32,768 * 8 = 262,144` (1 x 32K sequence/GPU, avoiding a 67 GiB bf16 logit allocation per GPU).
- Scoring: `model.py` sets `context = 32768`.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`, BOS-aligned `<= 32,768` chunk batching via `NC.load_chunk_offsets` when `align_to_bos=True`, contiguous slicing when `align_to_bos=False`) and supports dynamic `(num_tokens, max_seq_len, grad_accum_steps)`
   updates via `.send(...)` for the batch size schedule. Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0` keeps
   the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step on
   `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #46.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and warmup resets model, YaRN,
   `NorMuon` buffers and `DistAdam` state dicts before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) matching the
   `4 -> 7` skip connection and `[1.1, 0.0]` block lambda layout, using right-padded per-document causal SDPA
   (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`) and `NC.chunked_logits` bf16 `lm_head` + softcap cast to fp32
   (`out[0][None]` for batch 1).
6. Compatibility fixes:
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0.
   - Replaces unversioned `get_kernel('varunneal/flash-attention-3')` with
     `get_kernel("kernels-community/flash-attn3", version=1)` because `kernels 0.19.1` requires an explicit version or
     revision and `kernels-community/flash-attn3` v1 is cached offline for `torch 2.10.0+cu128`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps chunk index `idx` (train) / token offset `pos` (eval) to 0 at epoch end (not reached in 2,160 steps: 761.8M < 2.07B
   train tokens).
8. Training-loss log: records each step's detached GPU training loss in nats/token (`loss / targets.numel()`) and post-step
   `clock.total()` during the clocked loop without host syncs, all-reduces the 2,160-step loss vector across ranks after
   the clocked loop ends, and writes `<out>/train_curve.jsonl` on rank 0 via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
