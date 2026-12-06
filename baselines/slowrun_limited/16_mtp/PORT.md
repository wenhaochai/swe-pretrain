# Slowrun Limited #16: Add multi-token prediction loss (val loss 3.222, 57.1 min), SWE-PreTrain port (32K context lock)

- Record: Add multi-token prediction loss
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #16 (val loss 3.222, 57.1 mins)
- Date: 2026-04-09 (`04/09/26`)
- Contributors: @clarkkev
- Source: https://github.com/qlabs-eng/slowrun/blob/549997a53e88f9e6fed9ce18af86945e31257077/train.py (commit `549997a53e`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Upstream: [qlabs-eng/slowrun](https://github.com/qlabs-eng/slowrun), Limited Compute Track (1 hour) row #16 (04/09/26), contributor `@clarkkev` (Kevin Clark), commit `549997a53e88f9e6fed9ce18af86945e31257077` ("add multi-token prediction loss (#65)"), file `train.py` (saved verbatim as `orig_train.py`).
- Data prep at that commit (`prepare_data.py`): GPT-2 tiktoken, 100M train / 10M val tokens concatenated with leading `<|endoftext|>` per document, cut into consecutive `(T+1)`-token sequences, shuffled with `seed(43)` for train and `seed(42)` for val.
- Recipe: 30 layers, 14 heads, 1792 dim (`head_dim=128`), U-Net skip connections (`encoder_layers=15`), value projections (`ve_projs` + `ve_gate` on odd layers), per-head attention gates (`attn_gate`, 12 channels), RoPE (base 10000), SwiGLU MLP (`hidden=4864`), normal `N(0, 1/sqrt(n_embd))` `c_proj` init, `resid_lambdas=1.0`, `x0_lambdas=0.1`, logit tanh softcap `10.0`, dropout `0.1`, linear stochastic depth (`stoch_depth=0.05`); auxiliary multi-token prediction head (`mtp_weight=0.3`, `mtp_proj` + `mtp_block` predicting `t+2` tokens during training); decoder layer duplication (`dupe_layers=[15, 21)`, `dupe_loops=2`, 3 passes total) enabled from epoch 7 (`dupe_start_epoch=7`); batch 524,288 tokens, 11 epochs (~2,095 steps) with per-epoch batch reshuffling; `DistMuonAdamW` (`matrix_lr=0.01`, `scalar_lr=0.025`, `embedding_lr=0.0375`, `unembedding_lr=0.0005`, `weight_decay=1.3`, `warmdown_ratio=0.2`), SWA cosine LR cycling over the last 3 epochs (`swa_last_epochs=3`), and recency-weighted probability averaging across the last 3 epoch checkpoints (`logit_avg=3`); bf16 autocast; FlashAttention-3 (`kernels-community/flash-attn3` v1 required at training time on Hopper GPUs); seed 42.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`). Reads `<data>/{train,dev}/tokens.bin` (`uint32`) and `offsets.npy` (`int64 [N, 2]`) directly: `train` selects whole sessions in `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`swe_pretrain_common.slowrun_subset`, each starting with BOS `128000`), splits sessions longer than 32,768 into consecutive chunks (`swe_pretrain_common.chunk_offsets`), cuts into consecutive 32,769-token sequences, and shuffles with `RandomState(43)`; `dev` takes the first 10,000,000 tokens of `dev/tokens.bin`, cuts into 32,769-token sequences, and shuffles with `RandomState(42)`. Adds `--data`, `--out`, and `--seed` (`42 + --seed`, so `--seed 0` runs seed 42).
2. Vocab size `128,256` (`NC.VOCAB`, already a multiple of 64) in place of GPT-2's `50,257`. `token_bytes` comes from the Marin ByteLevel BPE `tokenizer.json` (`_marin_token_bytes`; BOS `128000` and EOS `128001` count 0 bytes, matching GPT-2 `<|endoftext|>`). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step. Training stops when the 3,600 s (1-hour) limited-track budget is spent.
4. Saving: at each completed epoch boundary, rank 0 saves inference weights (`bfloat16` for tensors with `>= 1024` elements, `float32` for small scalars, omitting the training-only `mtp_proj`/`mtp_block` head) and records whether `dupe_layers` was active. At the end of training, if at least 2 epoch checkpoints were saved, the last `<= 3` epoch checkpoints are written to `--out` (`ensemble_*.pt` + `model.pt`) with recency weights `w_i = (i + 1) / sum` in `config.json` via `NC.save_ckpt` (otherwise the final model state is saved as a single-member checkpoint), and temporary epoch files are deleted.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using PyTorch SDPA causal attention, per-checkpoint `dupe_layers` state, and row-chunked (`NC.chunked_logits` / `_ensemble_logits_1d`) fp32 log-probability averaging across the saved checkpoints.
6. Compatibility fixes (no algorithm change):
   - `_load_fa3()`: uses `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` (`kernels >= 0.19` requires an explicit version in offline environments).
   - `--device-batch-size` default set to `1` (`1 x 32,768` per GPU, `grad_accum_steps = 2`), keeping `TOTAL_BATCH_SIZE = 524,288` tokens/step exact while fitting 80 GB H100 memory.
   - `_softcapped_ce` and decoder-block `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` in training: computes `lm_head` + `tanh` softcap + cross-entropy in 4,096-row chunks (avoiding `[32768, 128256]` 50 GB logit allocations and 32-bit index limits) and checkpoints all encoder, decoder, and `mtp_block` activations so 30 layers + MTP + epoch-7 layer duplication fit within 80 GB H100 VRAM with identical forward values and gradients.
7. Wrap-around: none needed (multi-epoch iteration over the 100M-token subset is part of the recipe).
8. 32K lock:
   - `MAX_SEQ_LEN = 32768` (was `2048`); `GPTConfig.sequence_len = 32768`.
   - Every attention window (`long_w` and `short_w` in `_compute_window_sizes`) is fixed at `32,768` tokens (full causal attention over 32K; RoPE base `10000` and head dims unchanged).
   - Sessions longer than `32,768` tokens are split into consecutive `<= 32,768` chunks with zero dropped interior tokens.
   - Tokens per optimizer step remain `524,288` (`1 x 32,768 x 8 GPUs x 2 grad_accum = 524,288`, 0% change).
   - Scoring: `model.py` sets `context = 32768` with row-chunked logits.
9. training-loss log: rank 0 records `(clock.steps(), clock.total(), step_mean_loss)` on GPU after every clocked step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the loop ends.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup, SWA cosine LR cycling) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling, late-epoch checkpoint saving) maps each of the recipe's `11` epochs onto `p in [e/11, (e+1)/11)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` (early stopping is disabled at default `-1`, so in-training validation trains nothing and would only consume unclocked wall time; the judge evaluates Flash dev after training). Passing `--patience >= 0` or `--save-result` enables the in-training `dev` evaluations.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
