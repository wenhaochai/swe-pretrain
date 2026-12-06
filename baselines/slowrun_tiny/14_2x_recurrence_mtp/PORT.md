# Slowrun tiny #14: Merge 2x recurrence with latest changes (val loss 3.307, 14.1 min), SWE-PreTrain port (32K lock)

- Record: Merge 2x recurrence with latest changes
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #14 (val loss 3.307, 14.1 mins)
- Date: 2026-06-14 (`06/14/26`)
- Contributors: @neel04
- Source: https://github.com/qlabs-eng/slowrun/blob/d1fbdb76386347f1097ed051f4bebaef2c17758d/tiny/train.py (commit `d1fbdb7638`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `d1fbdb76386347f1097ed051f4bebaef2c17758d`
  ("Merge 2x recurrence with latest changes", 2026-06-14), by `@neel04`.
- Files at that commit, saved here verbatim: `orig_train.py` (`tiny/train.py`) and `orig_cuda_kernels.py`
  (`tiny/cuda_kernels.py`). Data prep: `prepare_data.py` at the same commit (`TRAIN_SHUFFLE_SEED = 43`,
  `VAL_SHUFFLE_SEED = 42`, 100M train / 10M val tokens).
- Recipe: 16-layer recurrent U-Net Transformer (`num_iterations=2`, `late-transition` schedule: `1x` for first 70% of
  steps, `2x` with `train_backprop_iterations=1` for final 30%, re-injecting `x_emb` each pass), 8 heads, 1024 wide,
  value embeddings, SwiGLU, half-truncated RoPE, partial key offset (`3, 7, 11, 15`), per-head attention gates,
  full-layer XSA (`xsa_mode="all"`), fused FP8 softcapped MTP (`mtp_predict=3`, `mtp_anneal_frac=0.66`), dropout 0.1;
  batch 524,288 tokens; 15 epochs (`~2850` steps, `max_train_steps=3040`) with per-epoch document reshuffling;
  DistMuonAdamW (`lr_multiplier=0.8`), 3-phase WD (`0.8 -> 0.1 -> 0.93`), warmdown ratio 0.4, EMA + SWA recency-weighted
  checkpoint averaging (last 4 epochs), stage precompilation before step 0; FA3 (`kernels-community/flash-attn3`);
  seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`, `_swe_pretrain_docs`). When given a SWE-PreTrain split dir, `DataLoader` builds `self.doc_tokens` from
   `<data>/<split>/{tokens.bin,offsets.npy}`: `train` selects whole sessions in `np.random.default_rng(0).permutation(N)`
   order up to 100,000,000 tokens (`swe_pretrain_common.slowrun_subset`: 2,297 sessions, 99,967,098 tokens, each led by BOS
   128000); `dev` takes the first 10,000,000 tokens of `dev/tokens.bin`. `default_shuffle_seed` keeps
   `prepare_data.py`'s seeds (43 train, 42 val). Adds `--data`, `--out`, `--seed` (`42 + --seed`, so `--seed 0` = 42).
2. Vocab 128256 (`NC.VOCAB`, multiple of 64 and 256) in place of 50257/50304 in `train.py` and `cuda_kernels.py`
   (`CE_KERNEL_VOCAB_SIZE = 128256`). Validation `token_bytes` comes from `tokenizer.json` (`_marin_token_bytes`: BOS
   128000 and EOS 128001 count 0 bytes, as EOT did); `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each
   optimizer step (`precompile_iteration_stages`, which calls `zero_grad` without updating weights or optimizer state,
   stays outside the clock as in the record). Training stops when the 900 s tiny-track budget is spent.
4. Saving: after the recipe's post-loop EMA and recency-weighted epoch-checkpoint averaging, rank 0 writes
   `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` and removes temporary epoch checkpoints.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) running the
   recipe's 2x recurrent `GPT.forward` via SDPA causal attention and `NC.chunked_logits` row-chunked fp32 softcap
   logits (`out[0][None]` for batch 1).
6. Compatibility fixes (no algorithm change):
   - `cuda_kernels.py`: 192 KiB smem cache (`98,304` bf16 values) + on-the-fly bf16 tanh recompute for the remaining
     `29,952` columns to stay within Hopper `sm_90`'s 227 KiB dynamic shared-memory limit (`__launch_bounds__(256, 1)`);
     64-bit `(int64_t)blockIdx.x * VOCAB_SIZE` row offsets; saturating `[-448, 448]` FP8 clamp before
     `.to(torch.float8_e4m3fn)`; `[-20, 20]` clamp before `--use_fast_math` `tanhf`; `target` bounds check; dead
     `logits, lse` omitted from `ctx.save_for_backward`.
   - `_eval_softcapped_ce`: 2,048-row chunked fp32 softcapped CE under `@torch._dynamo.disable`.
   - `--device-batch-size` default `1` (`1 x 32,768` per GPU, `grad_accum_steps = 2`) so `1x` and `2x` graphs fit in
     80 GB H100 memory (`2 x 32,768` OOMs at `V = 128,256`) while keeping `TOTAL_BATCH_SIZE = 524,288` tokens/step
     exact (`seqs_per_step = 8` rounds `usable` sequences from `3,040` to `3,048`, `num_train_steps: 2850 -> 2858`).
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
10. time-aware schedule (`docs/PORTING_32K.md`): `1x -> 2x` recurrence switch (`get_scheduled_iterations` at `p = 0.7`), MTP
    extra-head weight annealing (`get_mtp_weights` over `mtp_anneal_frac = 0.66`), LR warmdown (`get_lr_multiplier`), SWA
    cosine LR cycling over the last 4 epochs (`get_scheduled_lrm`), 3-phase weight decay (`get_wd`: `0.8 -> 0.1 -> 0.93`),
    Muon momentum warmup (`get_muon_momentum`), per-epoch EMA decay (`get_ema_beta`), and 15-epoch boundaries
    (`get_progress_epoch`: per-epoch document reshuffle `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA
    checkpoint saving/averaging over the last 4 epochs) follow effective progress
    `p = min(1.0, max(step / num_train_steps, clock.total() / budget))` (rank 0 `clock.total()` broadcast across DDP
    ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA and SWA evaluations on 10M dev tokens, outside the clock.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
