# Speedrun #34: 2025-09-18_Smear (2.547 min), SWE-PreTrain port (32K lock)

- Record: Smear token embeddings 1 position forward (`2025-09-18_Smear`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #34 (2.547 minutes)
- Date: 2025-09-18 (`09/18/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/9764e2a (commit `9764e2a`, `records/track_1_short/2025-09-18_Smear/18a1e5c7-947e-479d-bc3a-a57a61a98fc9.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #130, merge commit `9764e2a` (later folder-renamed in
  `8ead7fd`), by `@classiclarryd`.
- Record log: `records/track_1_short/2025-09-18_Smear/18a1e5c7-947e-479d-bc3a-a57a61a98fc9.txt`.
  `orig_train.py` is the exact 1,375-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh`
  (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: 1,645 steps in 152.661 s (2.544 min; README table 2.547 min; 152.755 s after final val), final val loss
  3.2796, peak memory 32,074 MiB.
- Recipe: adds 1-token forward embedding smear (`smear_gate = CastedLinear(12, 1)` + scalar `smear_lambda = scalars[60]`,
  `x[1:] += smear_lambda * sigmoid(smear_gate(x[1:, :12])) * x[:-1]` before input RMSNorm) on top of #33: 12 layers
  (skipping MLP at layer 0 and attention at layer 7), 6 heads of 128, model dim 768, 3 value embeddings (`012...012`),
  sigmoid-gated U-net skips, sparse attention gate, YaRN half-truncated RoPE (base 1024), FP8 `lm_head`
  (`torch._scaled_mm`), `30 * sigmoid(logits / 7.5)` softcap in fp32, `Muon` (lr 0.05 on hidden matrices + `smear_gate`,
  Triton symmetric Newton-Schulz) + `DistAdam` (lr 0.008, betas `(0.8, 0.95)`), linear cooldown over the last 50% of
  1,645 steps.
- Expected step count here: 1,645 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock (`docs/PORTING_32K.md`)

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`, `final_bm`) = 32,768 tokens (`ws = 256` with `block_size = 128`;
  `ws_schedule = (256,)`, `ws_validate = 256`, `ws_validate_final_layer = 256`, `short_bm = ws * block_size` instead of
  `(ws // 2) * block_size`).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
  (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
  giving `attn_scale = 0.18898`). No window or YaRN transitions occur during training.
- Data chunking and packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks
  of at most 32,768 tokens (BOS 128000 only at session starts); chunks are greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
- Tokens per optimizer step: the original recipe uses `2048 * 24 * 8 = 393,216` tokens/step (`49,152` tokens/GPU =
  `1.5 x 32,768`). Rounded to whole 32,768-token sequences per GPU (`2 x 32,768 = 65,536`/GPU), `train_batch_size` is
  `524,288` tokens/step (+33.3%, +131,072 tokens/step; 862.5M total tokens over 1,645 steps vs 646.8M). `val_batch_size`
  is `32,768 * 8 = 262,144` (`1 x 32,768`/GPU, 40 steps for the same 10,485,760 val tokens, avoiding a 67 GiB eval logit
  allocation per GPU at `V = 128,256`).
- Scoring: `model.py` sets `context = 32768` and uses `NC.chunked_logits` for the output head and softcap.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 125 steps and final step
   on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #34.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and warmup resets model, YaRN and
   optimizer state dicts before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using SDPA with
   causal + document (`NC.pack_chunk_doc_ids`: BOS and post-EOS boundaries) + 32K window mask, 1-token smear, exact
   parameter dtypes (`bf16` embeddings/linears, `fp32` QKVO/MLP/scalars), and `NC.chunked_logits` for
   `30 * sigmoid(lm_head(h).float() / 7.5)`.
6. Compatibility fixes:
   - Replaces `from flash_attn_interface import flash_attn_varlen_func` with
     `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface.flash_attn_varlen_func` (pre-cached
     FA3 build for `torch 2.10+cu128` on offline compute nodes).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0, and creates parent dirs for
     `logs/smear/<uuid>.txt`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,645 steps:
   862.5M < 2.07B train tokens).
8. 32K lock: documented in the section above.
9. Training-loss log: records each step's detached training loss (`nats/token`, divided by per-rank batch tokens) and
   `clock.total()` on GPU without synchronization inside the loop, averages the 1D step-loss vector across ranks after
   the loop ends, and writes all 1,645 lines to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
