# Speedrun #35: 2025-09-21_DropAttn (2.527 min), SWE-PreTrain port (32K lock)

- Record: Drop first attn layer, extend all long windows for validation, update schedule (`2025-09-21_DropAttn`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #35 (2.527 minutes)
- Date: 2025-09-21 (`09/21/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/43fddfa (commit `43fddfa`, `records/track_1_short/2025-09-21_DropAttn/01fc4a96-f2a0-47a1-8a6a-c7d10bac99fe.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #131, merge commit `43fddfa` (later folder-renamed in
  `8ead7fd`), by `@classiclarryd`.
- Record log: `records/track_1_short/2025-09-21_DropAttn/01fc4a96-f2a0-47a1-8a6a-c7d10bac99fe.txt`.
  `orig_train.py` is the exact 1,374-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh`
  (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: 1,680 steps (`num_iterations = 1640` + `iteration_extension = 40`) in 151.433 s (2.524 min; README table
  2.527 min; 151.526 s after final val), final val loss 3.2798, peak memory 31,255 MiB.
- Recipe: drops attention at layer 0 (so layer 0 is skipped completely: `for i in range(1, len(blocks))` and U-net skips
  run for `6 <= i < 11`), extends long attention window at layer 4 to `final_bm`, and trains 1,640 cooldown steps plus
  40 extension steps at minimum LR (`0.1x`). Keeps 1-token embedding smear, 6 heads of 128, model dim 768, 3 value
  embeddings, sparse attention gate, YaRN half-truncated RoPE (base 1024), FP8 `lm_head`, `30 * sigmoid(logits / 7.5)`
  softcap in fp32, `Muon` (lr 0.05) + `DistAdam` (lr 0.008).
- Expected step count here: 1,680 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock (`docs/PORTING_32K.md`)

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`short_bm`, `long_bm`, `final_bm`) = 32,768 tokens (`ws = 256` with `block_size = 128`;
  `ws_schedule = (256,)`, `ws_validate = 256`, `ws_validate_final_layer = 256`, `short_bm = ws * block_size` instead of
  `(ws // 2) * block_size`).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps RoPE base `1024` and half-truncated dims (`head_dim // 4`) and
  immediately applies `self.apply(3, 256)` once (`attn_scale = 0.18898`).
- Data chunking and packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks
  of at most 32,768 tokens (BOS 128000 only at session starts); chunks are greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
- Tokens per optimizer step: `2048 * 24 * 8 = 393,216` tokens/step (`49,152`/GPU = `1.5 x 32,768`) rounded to `2 x 32,768
  = 65,536`/GPU, giving `train_batch_size = 524,288` tokens/step (+33.3%, +131,072 tokens/step; 880.8M total tokens over
  1,680 steps vs 660.6M). `val_batch_size = 32,768 * 8 = 262,144` (`1 x 32,768`/GPU, 40 steps for 10,485,760 val tokens).
- Scoring: `model.py` sets `context = 32768` and uses `NC.chunked_logits` for the output head and softcap.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Adds `--data`, `--out`, `--seed` CLI arguments. Validation
   stays (every 125 steps and final step on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #35.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) matching #35's
   dropped layer-0 loop (`range(1, len(blocks))` and `6 <= i < 11` U-net skips), SDPA document-causal mask
   (`NC.pack_chunk_doc_ids`: BOS and post-EOS boundaries), exact parameter dtypes, and `NC.chunked_logits`.
6. Compatibility fixes:
   - Replaces `from flash_attn_interface import flash_attn_varlen_func` with
     `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface.flash_attn_varlen_func`.
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` and creates parent dirs for `logs/v1/<uuid>.txt`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,680 steps:
   880.8M < 2.07B train tokens).
8. 32K lock: documented in the section above.
9. Training-loss log: records each step's detached training loss (`nats/token`) and `clock.total()` on GPU without
   in-loop synchronization, averages the 1D step-loss vector across ranks after the loop ends, and writes all 1,680
   lines to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
