# Speedrun #3: 2024-10-04_Muon (Introduced the Muon optimizer, 24.9 min), SWE-PreTrain port (32K context lock)

- Record: Introduced the Muon optimizer (`2024-10-04_Muon`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #03 (24.9 minutes)
- Date: 2024-10-04 (`10/04/24`)
- Contributors: @kellerjordan0, @jxbz
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/b9979e6 (commit `b9979e6`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `b9979e6` / `cd06e20` (2024-10-04, HEAD of the repo on
  10/04/24 when record #3 was announced; the World Record table lists `none` for the log, and the README at `b9979e6`
  states: "This will train a 124M-parameter transformer for 7000 steps on 3.67B tokens of Fineweb, achieving ~3.280
  validation loss"). `train_gpt2.py` at `b9979e6` is saved verbatim as `orig_train.py` (identical to `cd06e20`, and
  differing from `c26c2a1` only by renaming `ProposedOptimizer` to `OrthogonalNesterov`) and `run.sh` is saved as
  `orig_run.sh`. Original record time: 24.9 min, 7000 steps.
- Recipe: GPT-2 `d12` (12 layers, 12 heads of 64, 768 wide, RoPE base 10000, RMSNorm, GELU MLP, `1 / sqrt(2 * n_layer)`
  residual attention scale, tied `wte`/`lm_head`), dense causal SDPA, 524,288 tokens per step (`8 x 64` sequences of
  1024), 7000 steps (3.67B tokens), `AdamW` on `lm_head` (`lr = 0.0018`, `betas = (0.9, 0.95)`, `weight_decay = 0`) +
  `OrthogonalNesterov` (initial unscaled Muon, `newtonschulz5` 5 steps, `nesterov = True`, `momentum = 0.95`,
  `lr = 10 * 0.0018 = 0.018`, replicated on all ranks) on `transformer.h`, trapezoidal schedule (`warmup_iters = 250`,
  `warmdown_iters = 2000`), fp32 weights under bf16 autocast, `torch.compile` (`coordinate_descent_tuning = True`).
  Unseeded. Expected step count here: 7000 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir and memory-map its `tokens.bin`
   (uint32 Marin ids) as one shard; `DistributedDataLoader` treats a directory as a single-shard list and casts slices
   via `int64` to `torch.long`. Batching is the recipe's own (contiguous tokens per rank, no document alignment or
   document mask). CLI defaults match `orig_run.sh`; `--data`, `--out`, and `--seed` are added (`--seed` accepted and
   unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50257 (the recipe does not pad 50257; 128256 is already a multiple of 128).
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` runs the final validation and save
   on the next pass.
4. Saving: `torch.save('logs/%s/state_step%06d.pt')` becomes `NC.save_ckpt(args.out, ...)` on rank 0.
5. `model.py`: copies `Rotary`, `apply_rotary_emb`, `rmsnorm`, `CausalSelfAttention`, `MLP`, `Block`, `GPTConfig`, and
   `GPT` unchanged, plus `logits_full()` (all positions, computing `lm_head` in row chunks via `NC.chunked_logits` to
   avoid 32K whole-window fp32 temporaries) and `load()`. Scoring uses bf16 autocast on CUDA, matching training, with
   `context = 32768`.
6. Compat fixes: none needed.
7. Wrap-around: 7000 x 524,288 = 3.67B tokens > 2.07B tokens in `train/tokens.bin` (~1.78 passes); the recipe's own
   `advance()` already wraps modulo shard count (`(self.current_shard + 1) % len(self.files)`), restarting cleanly at
   the start of `train/tokens.bin` with no code change.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (was 1024 in `orig_run.sh`).
   - `batch_size = 2` sequences per GPU (`2 x 32,768 = 65,536` tokens per GPU, `accumulation = 1`, matching
     `orig_run.sh`'s `64 x 1024 = 65,536`). Tokens per optimizer step across 8 GPUs stay `16 x 32,768 = 524,288`
     (unchanged, 0% change).
   - Full causal attention across all 32,768 positions (`is_causal=True`); RoPE base 10000 and head dim 64 unchanged.
   - Data: contiguous slices of `tokens.bin`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached GPU loss (nats/token, averaged across ranks as
   the recipe does) and `clock.total()` after `clock.stop()`, and writes all steps to `<out>/train_curve.jsonl` via
   `NC.log_train_point` after the clocked loop ends.

Validation stays: every 128 steps, 20 batches (`20 x 524,288 = 10,485,760` tokens) of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: none.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
