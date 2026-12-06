# Speedrun #42: 2025-10-27_FixMuonLR (2.313 min), SWE-PreTrain port (32K lock)

- Record: Update NorMuon LR, Step Logic (`2025-10-27_FixMuonLR`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #42 (2.313 minutes)
- Date: 2025-10-27 (`10/27/25`)
- Contributors: @varunneal
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/edf5cdb (commit `edf5cdb`, `records/track_1_short/2025-10-27_FixMuonLR/14afd380-d3d9-48d7-ad23-4c13cb96754b.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #146, commit `edf5cdb`, by `@varunneal`.
- Record log: `records/track_1_short/2025-10-27_FixMuonLR/14afd380-d3d9-48d7-ad23-4c13cb96754b.txt`. `orig_train.py` is the exact 1,459-line `train_gpt.py` printed at the top
  of that log; `orig_run.sh` is `run.sh` at `edf5cdb` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20250926+cu126`, Triton `3.5.0`, 2,285 steps (2,245 scheduled +
  40 extension) in 139.804 s (README table 2.313 min), final val loss 3.2780,
  peak memory 29,250 MiB.
- Recipe: 12 layers with layer 0 skipped (11 active blocks, skipping attention at block 7), 6 heads of 128, model dim 768, 1-position forward smear on input embeddings, backout residual from layer 8, `.12...012` value embeddings, sigmoid-gated U-net skips, sparse attention gate, YaRN half-truncated RoPE (base 1024), FP8 `lm_head`, bf16 training cross entropy with `30 * sigmoid(logits / 7.5)` softcap, vectorized `NorMuon` (lr 0.03, `c_fc.lr_mul = 2.0`, columnwise `qkvo_w` reshape before variance reduction, `beta2 = 0.95`, `reset()` after warmup) every step + `DistAdam` (lr 0.008, betas `(0.65, 0.95)`) on odd steps only, linear LR cooldown over the last 50% of 2,245 scheduled steps + 40 flat extension steps.
- Expected step count here: 2,285 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Replaces `BOSFinder` + `DataPreloader` partial shard scan
   with `BOSFinder.next_batch` greedy chunk packing over `NC.chunk_offsets` for BOS-aligned 32K training sequences and contiguous
   slices for validation. Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0` keeps the record's unseeded run;
   non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step on `dev/tokens.bin`,
   outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #42.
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
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 2,285 steps:
   599.0M < 2.07B train tokens).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
   - Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256,)`, `ws_final = 256`,
     `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes `(256, 256)`).
   - YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
     (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
     giving `attn_scale = 0.18898`). No window or YaRN transitions occur during training or validation.
   - Data chunking and packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks
     of at most 32,768 tokens (BOS 128000 only at session starts); chunks are greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
   - Tokens per optimizer step: **unchanged** at `262,144` tokens/step (`1 x 32,768` per GPU, identical to the original `2048 * 16 * 8 = 262,144`, 0% change; 599.0M total tokens over 2,285 steps). `val_batch_size` is `32,768 * 8 = 262,144` (1 x 32K sequence/GPU, 40 steps
     for the same 10,485,760 val tokens, avoiding a 67 GiB bf16 logit allocation per GPU at `V = 128,256`).
   - Scoring: `model.py` sets `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): keeps each step's detached training loss (nats/token) on the GPU and clock total
   (`clock.total()` after `clock.stop()`), averages the step losses across ranks once at `last_step` outside the clock,
   and writes every step to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
