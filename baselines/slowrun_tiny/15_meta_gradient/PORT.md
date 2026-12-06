# Slowrun tiny #15: First-order meta-gradient every step on the MLP matrices (val loss 3.295, 14.2 min), SWE-PreTrain port (32K lock)

- Record: First-order meta-gradient every step on the MLP matrices
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #15 (val loss 3.295, 14.2 mins)
- Date: 2026-09-05 (`09/05/26`)
- Contributors: @xingyudang
- Source: https://github.com/qlabs-eng/slowrun/blob/45bf3fdf229c2079f276142073838b924a333ba1/tiny/train.py (commit `45bf3fdf22`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `45bf3fdf229c2079f276142073838b924a333ba1`
  ("First-order meta-gradient every step on the MLP matrices", 2026-09-05), by `@xingyudang`.
- Files at that commit, saved here verbatim: `orig_train.py` (`tiny/train.py`) and `orig_cuda_kernels.py`
  (`tiny/cuda_kernels.py`). Data prep: `prepare_data.py` at the same commit (`TRAIN_SHUFFLE_SEED = 43`,
  `VAL_SHUFFLE_SEED = 42`, 100M train / 10M val tokens).
- Recipe: Identical architecture and schedules to #14 (16-layer 2x recurrent U-Net Transformer with `late-transition`
  `1x -> 2x` at 70%, 8 heads, 1024 wide, value embeddings, SwiGLU, half-truncated RoPE, partial key offset, attention
  gates, full-layer XSA, fused FP8 softcapped MTP `mtp_predict=3`, dropout 0.1, 15 epochs, batch 524,288 tokens,
  DistMuonAdamW `lr_multiplier=0.8`, 3-phase WD `0.8 -> 0.1 -> 0.93`, warmdown 0.4, EMA + SWA recency-weighted 4-epoch
  checkpoint averaging), plus an every-step first-order meta-gradient step (`mg_every=1`, `mg_step_norm=0.5`,
  `mg_step_schedule="const"`, `mg_plastic="mlp_all"`) splitting each rank's batch into two halves (adapt on first half,
  evaluate second half at adapted MLP matrices, restore Muon-owned MLP matrices, step on mean gradient); seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`, `_swe_pretrain_docs`). When given a SWE-PreTrain split dir, `DataLoader` builds `self.doc_tokens` from
   `<data>/<split>/{tokens.bin,offsets.npy}`: `train` selects whole sessions in `np.random.default_rng(0).permutation(N)`
   order up to 100,000,000 tokens (`swe_pretrain_common.slowrun_subset`: 2,297 sessions, 99,967,098 tokens, each led by BOS
   128000); `dev` takes the first 10,000,000 tokens of `dev/tokens.bin`. `default_shuffle_seed` keeps
   `prepare_data.py`'s seeds (43 train, 42 val). Adds `--data`, `--out`, and offsets `--seed` by `42 + --seed` (default
   0 -> seed 42, matching the record).
2. Vocab 128256 (`NC.VOCAB`, multiple of 64 and 256) in place of 50257/50304 in `train.py` and `cuda_kernels.py`
   (`CE_KERNEL_VOCAB_SIZE = 128256`). Validation `token_bytes` comes from `tokenizer.json` (`_marin_token_bytes`: BOS
   128000 and EOS 128001 count 0 bytes, as EOT did); `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each
   optimizer step (`precompile_iteration_stages` stays outside the clock and updates neither weights nor optimizer
   state). Training stops when the 900 s tiny-track budget is spent.
4. Saving: after the recipe's post-loop EMA and recency-weighted epoch-checkpoint averaging, rank 0 writes
   `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` and removes temporary epoch checkpoints.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) running the
   recipe's 2x recurrent `GPT.forward` via SDPA causal attention and `NC.chunked_logits` row-chunked fp32 softcap
   logits (`out[0][None]` for batch 1).
6. Compatibility fixes (no algorithm change):
   - `cuda_kernels.py`: 192 KiB smem cache (`98,304` bf16 values) + on-the-fly bf16 tanh recompute for the remaining
     `29,952` columns (`__launch_bounds__(256, 1)`); 64-bit `(int64_t)blockIdx.x * VOCAB_SIZE` row offsets; saturating
     `[-448, 448]` FP8 clamp before `.to(torch.float8_e4m3fn)`; `[-20, 20]` clamp before `--use_fast_math` `tanhf`;
     `target` bounds check; dead `logits, lse` omitted from `ctx.save_for_backward`.
   - `_eval_softcapped_ce`: 2,048-row chunked fp32 softcapped CE under `@torch._dynamo.disable`.
   - Precompile: when `MG and args.mg_every == 1 and grad_accum_steps == 1`, skips precompiling the unused full-batch
     `2 x 32,768` train graph (which OOMs 80 GB H100) and precompiles `eval` on `(2, 32768)` plus `train` on the
     `(1, 32768)` half-batch used at every step.
7. Wrap-around: none needed (multi-epoch is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`); `--device-batch-size` default `2` (`2 x 32,768 = 65,536` tokens/GPU, `grad_accum_steps = 1`; MG splits each rank's batch into two `1 x 32,768` half-batches).
   - `_compute_window_sizes`: both long and short windows are `(32768, 0)` (full causal attention over 32K;
     `WINDOW_PATTERN = "SSSL"` stays so partial key offset remains on layers `3, 7, 11, 15`).
   - Sessions > 32,768 tokens are split into consecutive `<= 32,768` chunks (`NC.chunk_offsets`; zero tokens dropped,
     BOS only at session starts) and packed end-to-end as documents in `DataLoader`.
   - Tokens per optimizer step: **524,288** (unchanged: `2 x 32,768 x 8 GPUs = 524,288`).
   - `model.py`: `context = 32768`, head + softcap computed via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each step's detached training loss tensor (`0.5 * (loss + loss_q)` across the two
   meta-gradient half-batches, or microbatch mean when MG is off) is kept on GPU; after `clock.stop()`, rank 0 appends
   `(clock.steps(), clock.total(), step_loss)` (the recipe does not all-reduce `train_loss`) and writes all steps to
   `<out>/train_curve.jsonl` after the clocked loop with `NC.log_train_point`.
10. time-aware schedule (`docs/PORTING_32K.md`): `1x -> 2x` recurrence switch (`get_scheduled_iterations` at `p = 0.7`), MTP
    extra-head weight annealing (`get_mtp_weights` over `mtp_anneal_frac = 0.66`), LR warmdown (`get_lr_multiplier`,
    also used by `mg_temporary_step` when `mg_step_schedule == "lr"`), SWA cosine LR cycling over the last 4 epochs
    (`get_scheduled_lrm`), 3-phase weight decay (`get_wd`: `0.8 -> 0.1 -> 0.93`), Muon momentum warmup
    (`get_muon_momentum`), per-epoch EMA decay (`get_ema_beta`), and 15-epoch boundaries (`get_progress_epoch`: per-epoch
    document reshuffle `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA checkpoint saving/averaging over
    the last 4 epochs) follow effective progress `p = min(1.0, max(step / num_train_steps, clock.total() / budget))`
    (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA and SWA evaluations on 10M dev tokens, outside the clock.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
