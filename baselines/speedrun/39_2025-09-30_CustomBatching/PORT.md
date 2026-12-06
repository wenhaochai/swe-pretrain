# Speedrun #39: 2025-09-30_CustomBatching (2.447 min), SWE-PreTrain port (32K lock)

- Record: Only update Adam params every other step, reduce batch size (`2025-09-30_CustomBatching`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #39 (2.447 minutes)
- Date: 2025-09-30 (`09/30/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/ebf2dfc (commit `ebf2dfc`, `records/track_1_short/2025-09-30_CustomBatching/40b101b1-77ea-45ea-a089-1d3a647daa22.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #136, commit `ebf2dfc`, by `@classiclarryd`.
- Record log: `records/track_1_short/2025-09-30_CustomBatching/40b101b1-77ea-45ea-a089-1d3a647daa22.txt`. `orig_train.py` is the exact 1,537-line `train_gpt.py` printed at the top
  of that log; `orig_run.sh` is `run.sh` at `ebf2dfc` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20250926+cu126`, Triton `3.5.0`, 2,420 steps (2,380 scheduled +
  40 extension) in 146.893 s (README table 2.447 min), final val loss 3.2747,
  peak memory 29,512 MiB.
- Recipe: 12 layers with layer 0 skipped (11 active blocks, skipping attention at block 7), 6 heads of 128, model dim 768, 1-position forward smear on input embeddings, `.12...012` value embeddings, sigmoid-gated U-net skips, sparse attention gate, YaRN half-truncated RoPE (base 1024), FP8 `lm_head`, bf16 training cross entropy with `30 * sigmoid(logits / 7.5)` softcap, `Muon` with Polar Express (lr 0.06, momentum warmup 300 steps and cooldown over final 50 steps) every step + `DistAdam` (lr 0.008, betas `(0.7, 0.95)`) stepped only on odd steps (2-step gradient accumulation on Adam parameters), linear LR cooldown over the last 40% of 2,380 scheduled steps + 40 extension steps.
- Expected step count here: 2,420 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Replaces `BOSFinder` + `DataPreloader` partial shard scan
   with `BOSFinder.next_batch` greedy chunk packing over `NC.chunk_offsets` for BOS-aligned 32K training sequences and contiguous
   slices for validation. Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0` keeps the record's unseeded run;
   non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step on `dev/tokens.bin`,
   outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #39.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (30 compile/warmup steps and validation stay outside the clock, and warmup resets
   model, YaRN and optimizer state before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using SDPA with
   a uniform boolean causal + document (`NC.pack_chunk_doc_ids`: BOS and post-EOS boundaries) + 32K window mask
   (avoiding SDPA kernel switches during `causal_check`), exact parameter dtypes (`bf16` embeddings/linears, `fp32`
   QKVO/MLP/scalars cast to `bf16` at use), and `NC.chunked_logits` for `fp32` scoring logits after
   `30 * sigmoid(logits / 7.5)` softcap.
6. Compatibility fixes:
   - Replaces `get_kernel('varunneal/flash-attention-3')` with `get_kernel('kernels-community/flash-attn3', version=1)`
     (`kernels 0.19` requires an explicit `version` or `revision` and `metadata.json`; the `v1` FA3
     build is cached in `HF_HOME` for `torch 2.10.0+cu128` on offline compute nodes with identical `flash_attn_varlen_func`
     semantics).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0, and creates parent directories for
     `logfile` (`os.makedirs(os.path.dirname(logfile), exist_ok=True)`).
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 2,420 steps:
   634.4M < 2.07B train tokens).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
   - Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256,)`, `ws_validate = 256`,
     `ws_long_validate = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes `(256, 256)`).
   - YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
     (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
     giving `attn_scale = 0.18898`). No window or YaRN transitions occur during training or validation.
   - Data chunking and packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks
     of at most 32,768 tokens (BOS 128000 only at session starts); chunks are greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
   - Tokens per optimizer step: **unchanged** at `262,144` tokens/step (`1 x 32,768` per GPU, identical to the original `2048 * 16 * 8 = 262,144`, 0% change; 634.4M total tokens over 2,420 steps). `val_batch_size` is `32,768 * 8 = 262,144` (1 x 32K sequence/GPU, 40 steps
     for the same 10,485,760 val tokens, avoiding a 67 GiB bf16 logit allocation per GPU at `V = 128,256`).
   - Scoring: `model.py` sets `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): keeps each step's detached training loss (nats/token) on the GPU and clock total
   (`clock.total()` after `clock.stop()`), averages the step losses across ranks once at `last_step` outside the clock,
   and writes every step to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
