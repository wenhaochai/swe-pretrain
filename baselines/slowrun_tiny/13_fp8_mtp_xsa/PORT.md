# Slowrun tiny #13: fp8 MTP + full-layer XSA (val loss 3.315, 13.9 min), SWE-PreTrain port (32K lock)

- Record: Add fp8 MTP + full-layer XSA
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #13 (val loss 3.315, 13.9 mins)
- Date: 2026-06-08 (`06/08/26`)
- Contributors: @Mister-dev-oss
- Source: https://github.com/qlabs-eng/slowrun/blob/9732ac294aba594a1fbb3aff1bb93cfdf2ce6788/tiny/train.py (commit `9732ac294a`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `9732ac294aba594a1fbb3aff1bb93cfdf2ce6788`
  ("Add fp8 MTP + full-layer XSA", 2026-06-08), by `@Mister-dev-oss`.
- Files at that commit, saved here verbatim: `orig_train.py` (`tiny/train.py`) and `orig_cuda_kernels.py`
  (`tiny/cuda_kernels.py`). Data prep: `prepare_data.py` at the same commit (`TRAIN_SHUFFLE_SEED = 43`,
  `VAL_SHUFFLE_SEED = 42`, 100M train / 10M val tokens, GPT-2 tiktoken `<|endoftext|>` document starts).
- Recipe: 16 layers, 8 heads, 1024 wide, U-Net skips, value embeddings on alternating layers, SwiGLU MLP,
  half-truncated RoPE (base 10000), partial key offset on long-window layers (`3, 7, 11, 15`), per-head attention
  gates, full-layer learnable XSA (`xsa_mode="all"`), `CastedLinearT` head + fused FP8 softcapped (15) multi-token
  prediction (`mtp_predict=3`, weights `[1.0, 0.5, 0.25]` annealing over 66% of training), dropout 0.1; batch 524,288
  tokens; 16 epochs (`max_train_steps=3040`) with per-epoch document reshuffling; DistMuonAdamW (Polar Express,
  `lr_multiplier=0.8`), 3-phase WD (`0.8 -> 0.1 -> 1.25`), warmdown ratio 0.6, EMA (`0.15`/epoch every 10 steps) +
  SWA cosine LR cycling and recency-weighted checkpoint averaging over the last 4 epochs; FA3
  (`kernels-community/flash-attn3`) with SDPA fallback; seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`, `_swe_pretrain_docs`). When given a SWE-PreTrain split dir, `DataLoader` builds `self.doc_tokens` from
   `<data>/<split>/{tokens.bin,offsets.npy}`: `train` selects whole sessions in `np.random.default_rng(0).permutation(N)`
   order up to 100,000,000 tokens (`swe_pretrain_common.slowrun_subset`: 2,297 sessions, 99,967,098 tokens, each led by BOS
   128000); `dev` takes the first 10,000,000 tokens of `dev/tokens.bin`. `default_shuffle_seed` keeps
   `prepare_data.py`'s seeds (43 train, 42 val). Per-epoch document reshuffling, sequence permutation and sharding are
   unchanged. Adds `--data`, `--out`, `--seed` (`42 + --seed`, so `--seed 0` runs seed 42).
2. Vocab 128256 (`NC.VOCAB`, already a multiple of 64 and 256) in place of 50257/50304 in `train.py` and
   `cuda_kernels.py` (`CE_KERNEL_VOCAB_SIZE = 128256`). Validation `token_bytes` comes from `tokenizer.json`
   (`_marin_token_bytes`: BOS 128000 and EOS 128001 count 0 bytes, as EOT did); `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each
   optimizer step (including step-1 `torch.compile`). Training stops when the 900 s tiny-track budget is spent (or at
   `max_train_steps` / epoch end).
4. Saving: after the recipe's post-loop EMA and recency-weighted epoch-checkpoint averaging, rank 0 writes
   `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` and removes temporary epoch checkpoints.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) with the recipe's
   model classes (no `cuda_kernels` import), SDPA causal attention, and `NC.chunked_logits` row-chunked fp32 softcap
   logits (`out[0][None]` for batch 1).
6. Compatibility fixes (no algorithm change):
   - `cuda_kernels.py`: `128256 * 2 B = 250.5 KiB` exceeds Hopper `sm_90`'s 227 KiB dynamic shared-memory limit; caches
     the first `98,304` bf16 tanh values (192 KiB) in shared memory and recomputes the remaining `29,952` values on the
     fly with the identical bf16 rounding (`__launch_bounds__(256, 1)`). Uses 64-bit `(int64_t)blockIdx.x * VOCAB_SIZE`
     row offsets so `n_rows * 128256` never overflows 32-bit indexing, clamps FP8 inputs to `[-448, 448]` before
     `.to(torch.float8_e4m3fn)` so entries past static scale saturate rather than turning into `NaN`, bounds `val/cap`
     to `[-20, 20]` before `--use_fast_math` `tanhf`, guards `target` bounds, and drops dead `logits, lse` from
     `ctx.save_for_backward` (saves 8 GiB VRAM).
   - `_eval_softcapped_ce`: chunks eval fp32 softcapped CE into 2,048-row slices under `@torch._dynamo.disable` to avoid
     33 GiB fp32 logit allocations and 32-bit Inductor index overflow at `V = 128,256`.
   - `--device-batch-size` default `1` (`1 x 32,768` per GPU, `grad_accum_steps = 2`) so each micro-step fits in 80 GB
     H100 memory (`2 x 32,768` OOMs at `V = 128,256`) while keeping `TOTAL_BATCH_SIZE = 524,288` tokens/step exact
     (`seqs_per_step = 8` rounds `usable` sequences from `3,040` to `3,048`, `max_train_steps = 3040` cap unchanged).
7. Wrap-around: none needed (multi-epoch is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`).
   - `_compute_window_sizes`: both long and short windows are `(32768, 0)` (full causal attention over 32K;
     `WINDOW_PATTERN = "SSSL"` stays so partial key offset remains on layers `3, 7, 11, 15`).
   - Sessions > 32,768 tokens are split into consecutive `<= 32,768` chunks (`NC.chunk_offsets`; zero tokens dropped,
     BOS only at session starts) and packed end-to-end as documents in `DataLoader`.
   - Tokens per optimizer step: **524,288** (unchanged: `1 x 32,768 x 8 GPUs x 2 grad_accum = 524,288`).
   - `model.py`: `context = 32768`, head + softcap computed via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each micro-step's detached training loss tensor is collected on GPU during the
   step; after `clock.stop()`, rank 0 appends `(clock.steps(), clock.total(), mean_step_loss)` (the recipe does not
   all-reduce `train_loss`) and writes all steps to `<out>/train_curve.jsonl` after the clocked loop with
   `NC.log_train_point`.
10. time-aware schedule (`docs/PORTING_32K.md`): MTP extra-head weight annealing (`get_mtp_weights` over `mtp_anneal_frac = 0.66`),
    LR warmdown (`get_lr_multiplier`), SWA cosine LR cycling over the last 4 epochs (`get_scheduled_lrm`), 3-phase weight
    decay (`get_wd`: `0.8 -> 0.1 -> 1.25`), Muon momentum warmup (`get_muon_momentum`), per-epoch EMA decay
    (`get_ema_beta`), and 16-epoch boundaries (`get_progress_epoch`: per-epoch document reshuffle
    `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA checkpoint saving/averaging over the last 4 epochs)
    follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))` (rank 0 `clock.total()`
    broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA and SWA evaluations on 10M dev tokens, outside the clock.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
