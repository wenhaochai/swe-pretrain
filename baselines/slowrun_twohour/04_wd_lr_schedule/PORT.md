# Slowrun two-hour #4: Add weight decay schedule, adjust learning rate schedule (val loss 3.150, 117.5 min), SWE-PreTrain port (32K lock)

- Record: Add weight decay schedule, adjust learning rate schedule
- Track and number: NanoGPT Slowrun Two-Hour Track (2 hours), #04 (val loss 3.150, 117.5 mins)
- Date: 2026-04-29 (`04/29/26`)
- Contributors: @shmublu
- Source: https://github.com/qlabs-eng/slowrun/blob/2ce395d576ea6755b19a83819f32930059cb2a84/two_hour/train.py (commit `2ce395d576`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Record: Slowrun Two-Hour Track #4 ("Add weight decay schedule, adjust learning rate schedule"), 2026-04-29, val loss
  3.150 in 117.5 min on 8xH100.
- Contributors: Shmuel Berman (`@shmublu`).
- Source: https://github.com/qlabs-eng/slowrun (README "Two hour track", row #4), commit
  `2ce395d576ea6755b19a83819f32930059cb2a84` ("Anti-phase WD sawtooth + sqrt warmdown for two hour track (#84)"), file
  `two_hour/train.py` (saved verbatim as `orig_train.py`). Data preparation reference: `prepare_data.py` at the same
  commit (`train_tokens = 100_000_000`, `val_tokens = 10_000_000`, sequence shuffle seeds 43 train / 42 val).
- Recipe: 30-layer, 14-head, 1792-dim U-Net Transformer (`head_dim = 128`, SwiGLU MLP `hidden = 4864`), alternating
  value projections (`ve_projs`) + gates, per-head sigmoid attention gate, Interleaved Head Attention (`use_iha = True`,
  `iha_mix_v = True`, `iha_lr = 0.02`), RoPE base 10000 (`--window-schedule = ""`), QK RMSNorm, normal `c_proj`
  initialization, dropout 0.1, linear stochastic depth 0.05, logit softcap 10.0, decoder layer duplication (`layers
  15..20`, 2 extra replay passes starting at epoch 14), auxiliary multi-token prediction head (`mtp_weight = 0.3` with
  `mtp_proj` + `mtp_block`), `DistMuonAdamW` with MuonEq-R row normalization and Polar Express (`ns_steps = 5`,
  `lr_multiplier = 0.25`, `matrix_lr = 0.01`, `scalar_lr = 0.025`, `embedding_lr = 0.0375`, `unembedding_lr = 0.0005`,
  `weight_decay = 1.3`), square-root LR warmdown (`warmdown_ratio = 0.2`, `warmdown_power = 0.5`), SWA cosine LR cycling
  over the last 8 epochs (`swa_last_epochs = 8`), anti-phase weight-decay schedule (hold at `1.0x` for first 40% of
  steps, linear decay to `0.65x` by SWA start, then sawtooth `0.65x -> 1.50x` per SWA epoch), batch size 524,288 tokens,
  22 epochs, and recency-weighted probability averaging over up to the last 11 completed epoch checkpoints
  (`logit_avg = 11`), seed 42.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`, `_swe_pretrain_sequences`). When given a SWE-PreTrain split directory, `DataLoader` reads
   `<data>/<split>/{tokens.bin,offsets.npy}`: `train` selects whole sessions in
   `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`swe_pretrain_common.slowrun_subset`: 2,297
   sessions, 99,967,098 tokens, each starting with BOS 128000), splits sessions longer than 32,768 tokens into
   consecutive `<= 32,768` chunks (`swe_pretrain_common.chunk_offsets`), cuts into `(T + 1)` sequences, and permutes with
   `prepare_data.py`'s seed 43; `dev` takes the first 10,000,000 tokens of `dev/tokens.bin` and permutes with seed 42.
   Adds `--data`, `--out`, and `--seed` (`42 + --seed`, so `--seed 0` runs seed 42).
2. Vocabulary size 128,256 (`NC.VOCAB`, already a multiple of 64) in place of 50,257. `token_bytes` for optional
   validation BPB is derived from `tokenizer.json` (`_marin_token_bytes`, with BOS 128000 and EOS 128001 counting 0
   bytes, replacing GPT-2 `<|endoftext|>`); `tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` and `clock.stop()` around each
   optimizer step. Training stops when the 7,200 s two-hour track budget is spent or after all 22 epochs complete.
4. Saving: captures final `orig_model` inference weights (stripping training-only `mtp_proj.*` and `mtp_block.*`
   parameters) and moves up to the last 11 completed epoch checkpoints (each stored without `mtp_*` weights, with
   `numel >= 1024` matrices in `bfloat16` matching CUDA `bfloat16` autocast and small scalar/IHA tensors in `float32`)
   into `--out` with the recipe's linear recency weights (`[1, 2, ..., n] / sum`, fixed a priori without consulting
   `dev`) and the post-training model's `dupe_layers` / `dupe_loops` state, writing `<out>/{model.pt, config.json,
   tokenizer.json}` via `NC.save_ckpt` and cleaning temporary checkpoint directories.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using SDPA causal
   attention (CPU and CUDA compatible) and row-chunked softcapped logits (`NC.chunked_logits` for a single checkpoint,
   or streaming `mmap = True` CPU checkpoints through one reusable GPU `GPT` buffer with `bfloat16` weights on CUDA and
   2,048-row chunked `log_softmax` + `torch.logaddexp` recency-weighted probability averaging when `>= 2` epoch
   checkpoints were completed, evaluating every member under the post-training model's `dupe_layers` / `dupe_loops`
   state exactly as `orig_train.py` does).
6. Compatibility fixes (no algorithm change):
   - FlashAttention-3 on Hopper loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface`
     (requires the `kernels-community/flash-attn3` v1 artifact in the local HF kernels cache when running offline on
     Hopper GPUs), with a PyTorch SDPA causal fallback elsewhere.
   - `--device-batch-size` defaults to `1` (`1 x 32,768` per GPU, `grad_accum_steps = 2`), keeping
     `TOTAL_BATCH_SIZE = 524,288` tokens/step exact while fitting 80 GiB H100 memory.
   - `_softcapped_ce`, `GPT.forward(targets=None)` (`NC.chunked_logits`), and `evaluate_bpb_logit_avg` compute
     `lm_head` + softcap + cross-entropy / target softmax in 2,048-row slices (exact same sum divided by valid token
     count and exact same gradients), avoiding simultaneous 33.6 GiB `[32768, 128256]` fp32 logit allocations; all
     encoder, decoder (including `dupe_layers` replay passes), and `mtp_block` blocks during training use
     `torch.utils.checkpoint.checkpoint` so 30 layers + layer duplication + MTP stay within 80 GiB H100 memory.
   - Offline W&B files write under `<out>/wandb`, and `dist.barrier()` synchronizes DDP ranks after epoch checkpoint
     saves.
7. Wrap-around: none needed (multi-epoch training is native to the recipe).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`).
   - `GPT.short_window = GPT.long_window = 32768`: both long and short windows are `(32768, 0)` from step 0 (full causal
     attention over 32,768 tokens; RoPE base 10000 and head dim 128 are unchanged).
   - Sessions longer than 32,768 tokens are split into consecutive `<= 32,768` chunks with zero dropped tokens.
   - Tokens per optimizer step: **524,288** (unchanged: `1 x 32,768 x 8 GPUs x 2 grad_accum = 524,288`, 0% change).
   - `model.py`: `context = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): each micro-step's detached training loss tensor is kept on GPU; after
   `clock.stop()`, rank 0 appends `(step, clock.total(), mean_step_loss)` and writes one line per step to
   `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup, anti-phase weight-decay schedule, SWA cosine LR cycling) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 7,200 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling, late-epoch checkpoint saving, window-schedule stage boundaries) maps each of the recipe's `22` epochs onto `p in [e/22, (e+1)/22)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (validation trains
nothing and affects no weights, checkpoints, or RNG state, while skipping it keeps non-clocked wall time well within the
judge's wall-time cap); epoch-boundary checkpoint saving for up to 11-checkpoint probability averaging stays active.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
