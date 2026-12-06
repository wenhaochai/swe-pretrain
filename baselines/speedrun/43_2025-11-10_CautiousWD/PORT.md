# Speedrun #43: 2025-11-10_CautiousWD (2.284 min), SWE-PreTrain port (32K lock)

- Record: Cautious Weight Decay w/ schedule (`2025-11-10_CautiousWD`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #43 (2.284 minutes)
- Date: 2025-11-10 (`11/10/25`)
- Contributors: @varunneal
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/29aefcf (commit `29aefcf`, `records/track_1_short/2025-11-10_CautiousWD/1aac0132-a891-4ed9-b358-0fd2abd1b019.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #154, commit `29aefcf` ("Cautious weight decay (-40 steps)
  (#154)"), by `varunneal`.
- Record log: `records/track_1_short/2025-11-10_CautiousWD/1aac0132-a891-4ed9-b358-0fd2abd1b019.txt`. `orig_train.py`
  is the exact 1,462-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh` at `29aefcf`
  (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20250926+cu126`, Triton `3.5.0`, 2,245 steps (2,205 scheduled + 40 extension) in
  137.582 s (2.293 min; 10-run mean 137.639 s, README table 2.284 min), final val loss 3.2784, peak memory 29,248 MiB.
- Recipe: 12 layers with layer 0 skipped (11 active blocks, skipping attention at block 7), 6 heads of 128, model dim
  768, 1-position forward smear on input embeddings, backout residual from layer 8, `.12...012` value embeddings,
  sigmoid-gated U-net skips (`1->10, 2->9, 3->8, 4->7, 5->6`), sparse attention gate, YaRN half-truncated RoPE (base
  1024), FP8 `lm_head`, bf16 sum cross-entropy during training with `30 * sigmoid(logits / 7.5)` softcap, `NorMuon`
  (Polar Express orthogonalization + Adafactor-style row/col second moment, `lr = 0.03`, `beta2 = 0.95`, **cautious
  weight decay** `wd = 1.2` gated by `(v_chunk * param_chunk) >= 0` on the LR schedule, custom `[1, 10, 16, 16]`
  8-GPU parameter grouping) every step + `DistAdam` (`lr = 0.008`, `betas = (0.65, 0.95)`, `eps = 1e-8`, `wd = 0.0`)
  on odd steps only.
- Expected step count here: 2,245 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256,)`, `ws_final = 256`,
  `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes
  `(256, 256)`).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
  (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
  giving `attn_scale = 0.18898`). No window or YaRN transitions occur during training or validation.
- Data chunking and BOS-aligned packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at most 32,768 tokens via `NC.load_chunk_offsets` (BOS 128000 only at session starts). When `align_to_bos=True`, `_swe_pretrain_data_generator` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks: every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary (`<= 32,768`), and `idx` advances unconditionally on every loop iteration (matching `BOSFinder`'s exact `(start, end)` token ranges on the chunk stream, including `+1` target lookahead and rank-tail truncation).
- Tokens per optimizer step: **unchanged** at `262,144` tokens/step (`1 x 32,768` per GPU, identical to the original
  `2048 * 16 * 8 = 262,144`, 0% change; 588.5M total tokens over 2,245 steps). `val_batch_size` is `32,768 * 8 = 262,144`
  (1 x 32K sequence/GPU, 40 steps for the same 10,485,760 val tokens, avoiding a 67 GiB bf16 logit allocation per GPU
  at `V = 128,256`).
- Scoring: `model.py` sets `context = 32768`.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`, BOS-aligned `<= 32,768` chunk batching via `NC.load_chunk_offsets` when `align_to_bos=True`, contiguous slicing when `align_to_bos=False`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step
   on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #43.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and warmup resets model, YaRN,
   `NorMuon` buffers and `DistAdam` state dicts before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using right-padded
   per-document causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS`
   document boundaries without BOS-triggered SDPA kernel switches during `causal_check`),
   `NC.chunked_logits` bf16 `lm_head` + softcap cast to fp32 (single 16.8 GiB fp32 logit buffer, returning `out[0][None]`
   for batch 1), and exact parameter dtypes.
6. Compatibility fixes:
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0.
   - Replaces unversioned `get_kernel('varunneal/flash-attention-3')` with
     `get_kernel("kernels-community/flash-attn3", version=1)` because `kernels 0.19.1` requires an explicit version or
     revision and `kernels-community/flash-attn3` v1 is cached offline for `torch 2.10.0+cu128`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps chunk index `idx` (train) / token offset `pos` (eval) to 0 at epoch end (not reached in 2,245 steps: 588.5M < 2.07B
   train tokens).
8. Training-loss log: records each step's detached GPU training loss in nats/token (`loss / targets.numel()`) and post-step
   `clock.total()` during the clocked loop without host syncs, all-reduces the 2,245-step loss vector across ranks after
   the clocked loop ends, and writes `<out>/train_curve.jsonl` on rank 0 via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
