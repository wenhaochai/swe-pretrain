# Speedrun #5: 2024-10-14_ModernArch (Pad embeddings, ReLU², zero-init projections, QK-norm, 15.2 min), SWE-PreTrain port (32K context lock)

- Record: Pad embeddings, ReLU², zero-init projections, QK-norm (`2024-10-14_ModernArch`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #05 (15.2 minutes)
- Date: 2024-10-14 (`10/14/24`)
- Contributors: @Grad62304977, @kellerjordan0
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/d80ac8e (commit `d80ac8e`, `records/track_1_short/2024-10-14_ModernArch/dabaaddd-237c-4ec9-939d-6608a9ed5e27.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record dir `records/track_1_short/2024-10-14_ModernArch/`
  (`train_gpt2.py` and log `dabaaddd-237c-4ec9-939d-6608a9ed5e27.txt`, added in commit `d80ac8e`, reorganized in
  `074a197`). `train_gpt2.py` in the record dir is byte-for-byte identical to the 516-line source embedded at the top
  of the log and is saved verbatim as `orig_train.py`. Logged run: PyTorch 2.4.1+cu121, 5100 steps, timed 910.55 s
  (15.2 min, 178.89 ms/step excluding steps 0-9), final val loss 3.2741.
- Recipe: 12 layers, 6 heads of 128, 768 wide, tied `wte`/`lm_head`, separate `c_q`/`c_k`/`c_v` projections, RoPE (base
  10000, cached bf16) followed by QK RMSNorm (`F.rms_norm`), ReLU^2 MLP, zero-inited `c_proj` in attention and MLP, no
  `1 / sqrt(2 * n_layer)` residual scale, dense causal SDPA; 524,288 tokens per step (`8 x 64` sequences of 1024); 5100
  steps (2.67B tokens); fused `AdamW` on `lm_head` (`lr = 0.0036`, `weight_decay = 0`, `betas = (0.9, 0.95)`) +
  replicated `Muon` on `transformer.h` (`lr = 0.1 * 0.0036 = 0.00036`, `momentum = 0.95`, `nesterov = True`,
  `newtonschulz5` 5 steps, `max(m, n)^0.5` scaling); no warmup (`warmup_iters = 0`), linear warmdown 1450 steps; fp32
  weights under bf16 autocast, `torch.compile` (`coordinate_descent_tuning = True`). Unseeded. Expected step count here:
  5100 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir and memory-map its `tokens.bin` (uint32
   Marin ids) as one shard; `DistributedDataLoader` treats a directory as a single-shard list and casts slices via `int64`
   to `torch.long`. Batching is the recipe's own (contiguous tokens per rank, no document alignment or document mask).
   `argparse` for `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted and unused: the record is
   unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50304 (128256 is already a multiple of 128).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` runs the final validation and save
   on the next pass.
4. Saving: `torch.save('logs/%s/state_step%06d.pt')` becomes `NC.save_ckpt(_nt.out, ...)` on rank 0.
5. `model.py`: copies `Rotary`, `apply_rotary_emb`, `CausalSelfAttention`, `MLP`, `Block`, `GPTConfig`, and `GPT`
   unchanged, plus `logits_full()` (all positions, computing `lm_head` in row chunks via `NC.chunked_logits` to avoid
   32K whole-window fp32 temporaries) and `load()`. Scoring uses bf16 autocast on CUDA, matching training, with
   `context = 32768`.
6. Compat fixes: none needed.
7. Wrap-around: 5100 x 524,288 = 2.67B tokens > 2.07B tokens in `train/tokens.bin` (~1.29 passes); the recipe's own
   `advance()` already wraps modulo shard count (`(self.current_shard + 1) % len(self.files)`), restarting cleanly at
   the start of `train/tokens.bin` with no code change.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was 1024).
   - `batch_size = 16` sequences across 8 GPUs (was `8 * 64 = 512`) and `device_batch_size = 2` sequences per GPU
     (was 64; `2 x 32,768 = 65,536` tokens per GPU, `train_accumulation_steps = 1`). Tokens per optimizer step stay
     `16 x 32,768 = 524,288` (unchanged, 0% change).
   - Full causal attention across all 32,768 positions (`is_causal=True`); RoPE base 10000 and head dim 128 unchanged.
   - Data: contiguous slices of `tokens.bin`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached GPU loss (nats/token, rank 0 as the recipe
   logs it) and `clock.total()` after `clock.stop()`, and writes all steps to `<out>/train_curve.jsonl` via
   `NC.log_train_point` after the clocked loop ends.

Validation stays: every 125 steps, 20 x 524,288 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: none.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
