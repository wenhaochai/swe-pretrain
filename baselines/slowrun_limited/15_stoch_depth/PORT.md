# Slowrun Limited #15: Add stochastic depth training (val loss 3.227, 58.5 min), SWE-PreTrain port (32K context lock)

- Record: Add stochastic depth training
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #15 (val loss 3.227, 58.5 mins)
- Date: 2026-04-06 (`04/06/26`)
- Contributors: @ChinmayK0607
- Source: https://github.com/qlabs-eng/slowrun/blob/038fa4b5ddcacd0d7232564ef3ff58cc97f759dc/train.py (commit `038fa4b5dd`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun (MIT Licence, Copyright (c) 2025 Q Labs), Limited Compute Track (1 hour) row #15, date 2026-04-06, contributor Chinmay Karkar (`@ChinmayK0607`), commit `038fa4b5ddcacd0d7232564ef3ff58cc97f759dc` ("Add stochastic depth (p_max=0.05) — val loss 3.230 -> 3.227 (#62)"), file `train.py` (saved verbatim as `orig_train.py`). Data prep: `prepare_data.py` at the same commit (GPT-2 tiktoken; 100M train / 10M val tokens cut into consecutive `(T+1)`-token sequences, shuffled with `RandomState(43)` for train and `RandomState(42)` for val).
- Recipe: identical to #14 (30 layers, 14 heads, 1792 wide, U-Net skip connections, alternating value projections + gates, per-head attention gate, RoPE base 10000, SwiGLU MLP, `N(0, n_embd ** -0.5)` `c_proj` init, `resid_lambdas` 1.0, `x0_lambdas` 0.1, logit tanh softcap 10, dropout 0.1, decoder layers 15-20 replayed 2 extra times from epoch 7, batch 524,288 tokens, 12 epochs over 100M tokens, `DistMuonAdamW` with `lr_multiplier = 0.25`, `weight_decay = 1.3`, `warmdown_ratio = 0.2`, SWA cosine LR cycling over the last 3 epochs, and 3-checkpoint probability averaging), plus linear-schedule stochastic depth (`--stoch-depth 0.05`, `drop_prob = 0.05 * layer_idx / (n_layer - 1)` blending each block output with identity during training); bf16 autocast; FA3 on Hopper (cached `kernels-community/flash-attn3` v1 required for offline training); seed 42; 1-hour (3,600 s) track cap.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `DataLoader` builds `prepare_data.py`'s sequences in memory from `<data>/{train,dev}/tokens.bin` (`uint32`) and `offsets.npy` (`_swe_pretrain_sequences`): train selects whole sessions in `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`NC.slowrun_subset`), splits sessions > 32,768 into consecutive chunks (`NC.chunk_offsets`), cuts into consecutive 32,769-token sequences, and shuffles with `RandomState(43)`; validation takes the first 10,000,000 tokens of `dev/tokens.bin`, cuts into 32,769-token sequences, and shuffles with `RandomState(42)`. `--data/--out/--seed` are added; seed is `42 + --seed` (`--seed 0` = 42).
2. Vocab 128,256 (`NC.VOCAB`) in place of tiktoken GPT-2's 50,257 (already a multiple of `pad_vocab_size_to = 64`). `token_bytes` (validation BPB only) comes from the Marin ByteLevel BPE tokenizer (`_marin_token_bytes`; BOS 128000 and EOS 128001 count 0 bytes, as GPT-2 EOT did). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step. Training stops when the 3,600 s budget (= the 1-hour track cap) is spent.
4. Saving: epoch checkpoints are written inside `<out>/_logit_avg_ckpts` with each epoch's `dupe_layers` state; after training, rank 0 saves the last `<= 3` epoch checkpoints with deterministic recency weights (`[1..n] / sum(1..n)`, matching row #12-#15's recency-weighted checkpoint probability ensemble; or `orig_model` when fewer than 2 epoch checkpoints exist) to `<out>/{model.pt, ensemble_*.pt, config.json, tokenizer.json}` via `NC.save_ckpt` and removes temporary files.
5. `model.py`: copies the recipe's model classes (including `GPTConfig.stoch_depth` and `Block.drop_prob`, inactive under `model.eval()`), uses an SDPA causal fallback for `flash_attn_func` (CPU- and GPU-capable), runs under bf16 autocast on CUDA, evaluates the recency-weighted probability ensemble in 2,048-row log-probability chunks (`_ensemble_logits_1d`, or `NC.chunked_logits` for a single checkpoint), and exposes `load(ckpt_dir, device)` with `context = 32768`.
6. Compat fixes: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` (`kernels 0.19` offline requirement on `torch 2.10.0+cu128`); `--device-batch-size` default set to `1` (`grad_accum_steps = 2`, keeping `TOTAL_BATCH_SIZE = 524,288` exact); row-chunked `_softcapped_ce` (4,096 rows with `torch.utils.checkpoint.checkpoint`) and activation checkpointing on all encoder and decoder blocks (`forward_hidden` / `_run_decoder_layers`, `preserve_rng_state=True` preserving exact stochastic-depth and dropout draws) and row-chunked softmax in `evaluate_bpb_logit_avg` so 30 layers + 12 replayed decoder layers at `T = 32,768, V = 128,256` fit 80 GB HBM3 and 32-bit Triton indexing without changing forward values or gradients.
7. Wrap-around: none needed (multi-epoch over the 100M subset is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was 2048); `GPTConfig.sequence_len = 32768`.
   - Every attention window (`long_w`, `short_w` in `_compute_window_sizes`) = 32,768 tokens (full causal attention over 32K; RoPE base 10000 and head dim 128 unchanged).
   - Sessions > 32,768 tokens are split into consecutive chunks of at most 32,768 tokens (`NC.chunk_offsets`; BOS only at session starts; no interior tokens dropped).
   - Tokens per optimizer step stay `524,288` (`1 x 32,768` per GPU x 8 GPUs x `grad_accum_steps = 2`; 0% change).
   - Scoring: `model.py` `context = 32768` with row-chunked ensemble log-probabilities / `NC.chunked_logits`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records `(step, clock.total(), step_loss)` on GPU after every clocked step (mean detached microbatch CE in nats/token) and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after training ends.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup, SWA cosine LR cycling) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling, late-epoch checkpoint saving) maps each of the recipe's `12` epochs onto `p in [e/12, (e+1)/12)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (early stopping is disabled at default `-1`, so unclocked `dev` passes train nothing; passing `--patience >= 0` or `--save-result` enables them).
GPT-2-tied parts: tiktoken and the EOT 0-byte rule (replaced with Marin tokenizer and BOS/EOS 0-byte rule).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
