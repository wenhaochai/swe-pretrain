# Speedrun #29: 2025-09-03_FA3 (2.731 min), SWE-PreTrain port (32K context lock)

- Record: Flash Attention 3, 2048 max_doc_len, update ws schedule (`2025-09-03_FA3`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #29 (2.731 minutes)
- Date: 2025-09-03 (`09/03/25`)
- Contributors: @varunneal
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/265d55d (commit `265d55d`, `records/track_1_short/2025-09-03_FA3/44fc1276-0510-4961-92c0-730c65e5feba.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #118, merge commit `265d55d` (later reorganized in `8ead7fd`),
  by `@varunneal`.
- Record log: `records/track_1_short/2025-09-03_FA3/44fc1276-0510-4961-92c0-730c65e5feba.txt`. `orig_train.py` is the
  exact 1,060-line `train_gpt.py` printed at the top of that log (byte-identical to `265d55d:train_gpt.py`);
  `orig_run.sh` is `run.sh` at `265d55d` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.9.0.dev20250718+cu126`, Triton `3.4.0`, 1,670 steps in 163.621 s (2.727 min; README table
  2.731 min), final val loss 3.2755, peak memory 34,217 MiB.
- Recipe: 12 layers (skipping attention at layer 7; all 12 layers keep MLP), 6 heads of 128, model dim 768, 3 value
  embeddings (`012...012`), linear U-net skips (`skip_weights` init 1.0), sparse attention gate (`CastedLinear(12, 6)`),
  half-truncated RoPE (base 1024, fp32 `cos`/`sin`), constant `attn_scale = 0.12`, FlashAttention 3 (`flash_attn_varlen_func`),
  FP8 `lm_head` (`torch._scaled_mm`), `30 * sigmoid(logits / 7.5)` softcap in fp32, `Muon` (lr 0.05, Triton symmetric
  Newton-Schulz) + `DistAdam` (lr 0.008, betas `(0.8, 0.95)`, eps `1e-10`), linear cooldown over the last 45% of 1,670
  steps, 30 untimed warmup steps undone via `initial_state` restore.
- Expected step count here: 1,670 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 125 steps and final step
   on `dev/tokens.bin`, unaligned as in the record, outside the clock; trains nothing).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   GPT-2-tied parts: only `BOS_ID` (`50256` -> `128000`).
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the `TRAINING SECTION` (compile/warmup and validation stay outside the clock, and warmup restores
   `initial_state` before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) copying the
   record's classes (`Rotary` in fp32, `attn_scale = 0.12`, all 12 MLPs, linear U-net skips, bf16 embeddings, fp32
   linears/blocks/scalars), using `F.scaled_dot_product_attention` with the dense boolean causal + document
   (`NC.pack_chunk_doc_ids`: BOS and post-EOS boundaries) + 32K window mask, and computing `lm_head` + softcap
   row-chunked via `NC.chunked_logits`.
6. Compatibility fixes:
   - Replaces `from flash_attn_interface import flash_attn_varlen_func` with
     `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface.flash_attn_varlen_func` (the cached
     FA3 build for `torch 2.10.0+cu128` on offline nodes).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0, and creates parent dirs for
     `logfile`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,670 steps:
   875.6M < 2.07B train tokens).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len = 32768` (was `128 * 16 = 2048`).
   - Attention windows: `ws_schedule = (256,)` (was `(3, 7, 11)`), and both `long_bm` and `short_bm` are set to
     `ws * block_size = 32,768` tokens from step 0 (replacing `(ws // 2) * block_size` on `short_bm`; no window warmup).
     Half-truncated RoPE (base 1024, dim `head_dim // 4`) is unchanged.
   - Data chunking and packing: sessions > 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at
     most 32,768 tokens (BOS 128000 only at session starts) and packed into 32,768-token sequences via the recipe's `BOSFinder.next_batch` greedy chunk aligner (`NC.chunk_offsets`) with document boundaries in `cu_seqlens`.
   - Tokens per optimizer step: original `2048 * 24 * 8 = 393,216` tokens/step (`49,152`/GPU = `1.5 x 32,768`). Rounded
     to whole 32,768-token sequences per GPU (`2 x 32,768 = 65,536`/GPU), `train_batch_size = 524,288` tokens/step
     (+33.3%, +131,072 tokens/step; 875.6M total tokens over 1,670 steps vs 656.7M). `val_batch_size = 32,768 * 8 =
     262,144` (`1 x 32,768`/GPU, 40 steps for the same 10,485,760 val tokens).
   - Scoring: `model.py` sets `context = 32768` and computes `lm_head` + softcap row-chunked via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each step's detached summed loss tensor on rank 0 is kept on GPU and divided by
   the step's token count (`targets.numel()`, giving nats/token; the recipe does not all-reduce `train_loss`) after
   `clock.stop()` alongside `(clock.steps(), clock.total())`, then written for all 1,670 steps to
   `<out>/train_curve.jsonl` after the clocked loop via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
