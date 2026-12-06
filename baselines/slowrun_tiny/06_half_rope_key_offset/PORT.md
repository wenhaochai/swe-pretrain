# Slowrun tiny #6: Half truncated RoPE, partial key offset, residual lambdas to 1.1 (val loss 3.374, 14.8 min), SWE-PreTrain port (32K context lock)

- Record: Half truncated RoPE, partial key offset, residual lambdas to 1.1
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #06 (val loss 3.374, 14.8 mins)
- Date: 2026-03-06 (`03/06/26`)
- Contributors: @ChinmayK0607
- Source: https://github.com/qlabs-eng/slowrun/blob/ed62160275273197c3a996c4469d735a05c5eedb/tiny/train.py (commit `ed62160275`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `ed62160275273197c3a996c4469d735a05c5eedb` ("Implement half
  truncated RoPE, partial key offset, residual lambdas init=1.1 (#29)", 2026-03-06), by `@ChinmayK0607`, file
  `tiny/train.py` (saved verbatim as `orig_train.py`). Data prep: `prepare_data.py` at the same commit.
- Recipe: builds on #5 (16 layers, 8 heads, 1024 wide, SwiGLU MLP, U-Net skips, `ve_projs` + `ve_gate`, per-head
  `attn_gate`, QK RMSNorm, softcap 15, dropout 0.1, `DistMuonAdamW`, wd 0.8, warmdown ratio 0.6) and adds:
  (a) half-truncated RoPE (base 10000 on `head_dim // 4` pairs, zeros on the stationary half), (b) partial key offset
  shifting the stationary half of `k` forward by 1 position on `'L'` / final layers (`3, 7, 11, 15`), and
  (c) `resid_lambdas` initialized to `1.1` (was `1.0`). Batch 524,288 tokens, 16 epochs over 100M tokens (~3048 steps),
  seed 42, 15-minute (900 s) cap.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `DataLoader` builds `prepare_data.py`'s sequences in memory when given a SWE-PreTrain split dir
   (`_swe_pretrain_sequences`): train = whole sessions of `train/tokens.bin` in `np.random.default_rng(0).permutation(N)`
   order (`NC.slowrun_subset`, 2,297 sessions, 99,967,098 tokens) concatenated into a flat stream (each session led by
   BOS 128000 and ended by EOS 128001); validation = first 10,000,000 tokens of `dev/tokens.bin`. Both are split into
   consecutive `(T+1)`-token sequences (remainder dropped) and shuffled with `RandomState(43)` (train) and
   `RandomState(42)` (dev), matching `prepare_data.py`. `--data/--out/--seed` are added; seed is `42 + --seed`.
2. Vocab 128256 (`NC.VOCAB`) in place of tiktoken GPT-2's 50257. `token_bytes` (validation BPB only) comes from the
   Marin tokenizer (`_marin_token_bytes`; BOS/EOS count 0 bytes). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`, `clock.start()` after `t0`, `clock.stop()`
   after `dt`; the loop breaks when the 900 s budget (= the tiny track's 15-minute cap) is spent.
4. Saving: after the loop, rank 0 writes `NC.save_ckpt(args.out, ...)`.
5. `model.py`: copies the record's model classes (including half-truncated RoPE and partial key offset); scoring takes
   the recipe's SDPA path of `flash_attn_func`, evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits`
   (returning `out[0][None]` for batch 1), runs under bf16 autocast on CUDA with `wte` in bf16 as in training, and
   exposes `context = 32768`.
6. Compat fixes: `_load_fa3()` loads `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface` in
   place of unversioned `varunneal/flash-attention-3` (`kernels 0.19` offline requirement on `torch 2.10.0+cu128`).
7. Wrap-around: none needed (multi-epoch is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was 2048).
   - `--device-batch-size` default = `1` (was 16): `1 x 32,768 = 32,768` tokens/GPU/micro-step (identical to `16 x 2048`),
     `grad_accum_steps = 2`, and `TOTAL_BATCH_SIZE = 524,288` tokens/step (unchanged, 0% change).
   - Every attention window (`L` and `S` in `_compute_window_sizes`) is `32,768` tokens (full causal attention within
     32K; was `sequence_len // 2` on `S`). `WINDOW_PATTERN = "SSSL"` stays so `use_key_offset` applies to the same
     layers (`3, 7, 11, 15`). Half-truncated RoPE (`base = 10000`, `half = head_dim // 4`) is unchanged.
   - Data: contiguous stream of full sessions from `slowrun_subset` cut into 32,769-token sequences; no interior token
     is dropped.
   - Scoring: `model.py` `context = 32768`, head + softcap computed via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each step's mean detached microbatch loss tensor stays on GPU during the clocked
   loop (`(clock.steps(), clock.total(), mean_micro_loss)` appended on rank 0 after `clock.stop()`) and is written after
   the loop to `<out>/train_curve.jsonl` via `NC.log_train_point`.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), Muon momentum warmup (`get_muon_momentum`),
    and 16-epoch boundaries (`get_progress_epoch`, per-epoch batch reshuffle `DataLoader.advance_to_epoch`, and
    epoch-boundary validation) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))`
    (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial eval and each epoch boundary on 10M dev tokens (38 micro-steps), outside the clock.
GPT-2-tied parts: tiktoken and the EOT 0-byte rule in validation BPB (replaced as above).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
