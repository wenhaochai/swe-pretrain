# Slowrun limited #20: Add weight decay schedule, adjust learning rate schedule (val loss 3.195, 59.0 min), SWE-PreTrain port (32K context lock)

- Record: Add weight decay schedule, adjust learning rate schedule
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #20 (val loss 3.195, 59.0 mins)
- Date: 2026-04-26 (`04/26/26`)
- Contributors: @shmublu
- Source: https://github.com/qlabs-eng/slowrun/blob/571b296eda47bdd291937d017ea49f23317088cb/train.py (commit `571b296eda`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Record: NanoGPT Slowrun Limited Compute Track (1 hour) #20, "Add weight decay schedule, adjust learning rate schedule", 04/26/26, val loss 3.195 in 59.0 min.
- Contributors: `shmublu` (`https://x.com/ShmuelBerman`).
- Source: `https://github.com/qlabs-eng/slowrun`, README "Limited Compute Track (1 hour)" row #20, commit `571b296eda47bdd291937d017ea49f23317088cb`, file `train.py` (saved verbatim as `orig_train.py`). Data preparation reference: `prepare_data.py` at the same commit (`TRAIN_SHUFFLE_SEED = 43`, `VAL_SHUFFLE_SEED = 42`, 100M train / 10M val tokens).
- Runtime requirement: Hopper GPU (`sm_90`) with `kernels-community/flash-attn3` (`version=1`) available in the local `kernels` cache for `train.py` (`model.py` uses PyTorch SDPA and has no custom-kernel dependency).
- Recipe: Identical architecture and setup to #19 (30-layer, 14-head, 1792-dim U-Net SwiGLU Transformer with value projections, attention gates, IHA, layers `15..20` replayed `2` extra times from epoch `7`, MTP head `mtp_weight=0.3`, softcap `10.0`, dropout `0.1`, stochastic depth `0.05`, `DistMuonAdamW` with MuonEq-R, batch `524,288` tokens, `11` epochs with per-epoch document-level reshuffling, SWA over last `3` epochs, linear recency-weighted `logit_avg=3`), plus a square-root LR warmdown (`WARMDOWN_POWER = 0.5`) and an anti-phase weight-decay schedule (`get_wd_multiplier`: hold `1.0x` for first `40%`, decay to `0.65x` by SWA start, then sawtooth `0.65x -> 1.50x` per SWA epoch); seed `42`.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_docs`, `DataLoader`). When passed a SWE-PreTrain split directory, `DataLoader` reads `<data>/<split>/{tokens.bin,offsets.npy}`: `train` selects whole sessions in `np.random.default_rng(0).permutation(N)` order up to `100,000,000` tokens (`swe_pretrain_common.slowrun_subset`, each session led by Marin `BOS_ID = 128000`); `dev` takes the first `10,000,000` tokens of `dev/tokens.bin`. Keeps `prepare_data.py`'s shuffle seeds (`43` train, `42` val) and per-epoch document reshuffling. Adds `--data`, `--out`, and `--seed` (`42 + --seed`, so `--seed 0` matches seed `42`).
2. Vocab `128,256` (`NC.VOCAB`, already a multiple of `64` and `8`) in place of GPT-2's `50,257`. Replaces `tiktoken` and the GPT-2 EOT 0-byte rule with Marin ByteLevel BPE byte lengths (`_marin_token_bytes`; `BOS = 128000` and `EOS = 128001` count `0` bytes).
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step. Training stops when the 1-hour (`3,600` s) limited-track budget is spent; the 11-epoch LR and WD schedules are not stretched.
4. Saving: after training, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`, plus the saved late epoch checkpoints (`logit_avg_*.pt`, recording each checkpoint's `dupe_layers` state and linear recency weight `w_i = (i + 1) / sum`) when at least `2` epochs completed, and cleans up temporary checkpoint directories.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) copying `GPT` from `orig_train.py`, using PyTorch causal SDPA, evaluating the recipe's recency-weighted probability ensemble over the saved epoch checkpoints (or the single final model when fewer than `2` epochs completed) via row-chunked `NC.chunked_logits` (`out[None]` for batch 1).
6. Compatibility fixes (no algorithm change):
   - `_load_fa3()`: `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` for offline `kernels` compatibility on `torch 2.10+cu128`.
   - Memory at `T = 32,768, V = 128,256` on 80 GB H100: `--device-batch-size` default set to `1` (`grad_accum_steps = 2`, keeping `TOTAL_BATCH_SIZE = 524,288` exact); non-reentrant activation checkpointing on `Block.mlp` during training so 43 layer passes fit comfortably in 80 GB; 4,096-row chunked softcap cross-entropy (`_chunked_softcap_ce` for training `lm_loss` and `mtp_loss`, `_eval_softcapped_ce` and chunked softmax for evaluation) to avoid 16.8 GB logits allocations and 32-bit index overflow.
7. Wrap-around: none needed (multi-epoch over the 100M-token subset is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`); `GPTConfig.sequence_len = 32768`.
   - `_compute_window_sizes`: both long and short windows are `(32768, 0)` (full causal attention over 32K).
   - Sessions longer than `32,768` tokens are split into consecutive `<= 32,768` chunks (`NC.chunk_offsets`; zero tokens dropped, BOS only at session starts).
   - Tokens per optimizer step: `524,288` (`1 x 32,768 x 8 GPUs x 2 grad_accum = 524,288`, `0%` change).
   - Scoring: `model.py` `context = 32768` with `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached microbatch-mean `lm_loss` tensor (nats/token) on GPU together with `clock.total()` after `clock.stop()`, and writes all steps to `<out>/train_curve.jsonl` after the clocked loop via `NC.log_train_point`.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup, anti-phase weight-decay schedule, SWA cosine LR cycling) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling, late-epoch checkpoint saving) maps each of the recipe's `11` epochs onto `p in [e/11, (e+1)/11)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (early stopping is disabled at default `-1`, so unclocked `dev` passes train nothing and would only consume wall time; passing `--patience >= 0` or `--save-result` enables the in-training `dev` evaluations).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
