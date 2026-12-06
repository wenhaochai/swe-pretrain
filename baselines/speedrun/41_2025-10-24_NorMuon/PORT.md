# Speedrun #41: 2025-10-24_NorMuon (2.345 min), SWE-PreTrain port (32K lock)

- Record: NorMuon (`2025-10-24_NorMuon`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #41 (2.345 minutes)
- Date: 2025-10-24 (`10/24/25`)
- Contributors: @li_zichong
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/9f0d8ca (commit `9f0d8ca`, `records/track_1_short/2025-10-24_NorMuon/088a77ee-9b67-475a-bbb9-3e92e4698799.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #144, commit `9f0d8ca` ("New WR (-15 steps/-0.7s): Implement
  NorMuon on latest version (#144)"), by `li_zichong`.
- Record log: `records/track_1_short/2025-10-24_NorMuon/088a77ee-9b67-475a-bbb9-3e92e4698799.txt`. `orig_train.py` is
  the exact 1,792-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh` at `9f0d8ca`
  (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251022+cu126`, Triton `3.5.0`, 2,315 steps (2,275 scheduled + 40 extension) in
  140.525 s (2.342 min; README table 2.345 min), final val loss 3.2783, peak memory 29,226 MiB.
- Recipe: 12 layers with layer 0 skipped (11 active blocks, skipping attention at block 7), 6 heads of 128, model dim
  768, 1-position forward smear on input embeddings, backout residual from layer 8, `.12...012` value embeddings,
  sigmoid-gated U-net skips, sparse attention gate, YaRN half-truncated RoPE (base 1024), FP8 `lm_head`, bf16 cross
  entropy during training with `30 * sigmoid(logits / 7.5)` softcap, `NorMuon` (Polar Express orthogonalization +
  Adafactor-style row/col second moment, lr 0.06, `beta2 = 0.95`, custom 8-GPU parameter grouping) every step +
  `DistAdam` (lr 0.008, betas `(0.65, 0.95)`) on odd steps only.
- Expected step count here: 2,315 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256,)`, `ws_validate = 256`,
  `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes
  `(256, 256)`).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
  (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
  giving `attn_scale = 0.18898`). No window or YaRN transitions occur during training or validation.
- Data chunking and BOS-aligned packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at most 32,768 tokens via `NC.load_chunk_offsets` (BOS 128000 only at session starts). When `align_to_bos=True`, `_swe_pretrain_data_generator` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks: every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary (`<= 32,768`), and `idx` advances unconditionally on every loop iteration (matching `BOSFinder`'s exact `(start, end)` token ranges on the chunk stream, including `+1` target lookahead and rank-tail truncation).
- Tokens per optimizer step: **unchanged** at `262,144` tokens/step (`1 x 32,768` per GPU, identical to the original
  `2048 * 16 * 8 = 262,144`, 0% change; 606.9M total tokens over 2,315 steps). `val_batch_size` is `32,768 * 8 = 262,144`
  (1 x 32K sequence/GPU, 40 steps for the same 10,485,760 val tokens, avoiding a 67 GiB bf16 logit allocation per GPU
  at `V = 128,256`).
- Scoring: `model.py` sets `context = 32768`.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`, BOS-aligned `<= 32,768` chunk batching via `NC.load_chunk_offsets` when `align_to_bos=True`, contiguous slicing when `align_to_bos=False`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step
   on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #41.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and warmup resets model, YaRN and
   optimizer state dicts before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using right-padded
   per-document causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS`
   document boundaries without token-dependent backend switching), `NC.chunked_logits` for row-chunked `lm_head` +
   `bf16` softcap `30 * sigmoid(logits / 7.5)` cast to `fp32`, and exact parameter dtypes (`bf16` embeddings/linears,
   `fp32` QKVO/MLP/scalars cast to `bf16` at use).
6. Compatibility fixes: replaces `get_kernel('varunneal/flash-attention-3')` with
   `get_kernel("kernels-community/flash-attn3", version=1)` (`kernels 0.19.1` requires an explicit `version=` or
   `revision=`; cached for `torch 2.10+cu128` offline), and binds the startup dummy `.backward()` tensor to `LOCAL_RANK`
   instead of rank 0.
7. Wrap-around: `_swe_pretrain_data_generator` wraps chunk index `idx` (train) / token offset `pos` (eval) to 0 at epoch end (not reached in 2,315 steps: 606.9M < 2.07B
   train tokens).
8. 32K lock: `train_max_seq_len = 32768`, all attention windows and YaRN fixed at 32,768 from step 0,
   BOS-aligned <=32,768 session chunk batching, `train_batch_size = 262144` (0% change), and `model.py`
   `context = 32768` (details in the section above).
9. Training-loss log: each rank records its detached per-token training loss (`sum(loss) / tokens`,
   nats/token) on GPU and `clock.total()` after `clock.stop()` on every step; after the training loop ends, losses are
   averaged across all 8 ranks via `dist.all_reduce` and rank 0 writes all 2,315 steps to `<out>/train_curve.jsonl` via
   `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
