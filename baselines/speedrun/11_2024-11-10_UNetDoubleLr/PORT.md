# Speedrun #11: 2024-11-10_UNetDoubleLr (U-net pattern skip connections & double lr, 7.2 min), SWE-PreTrain port (32K context lock)

- Record: U-net pattern skip connections & double lr (`2024-11-10_UNetDoubleLr`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #11 (7.2 minutes)
- Date: 2024-11-10 (`11/10/24`)
- Contributors: @brendanh0gan
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/551ec61 (commit `551ec61`, `records/track_1_short/2024-11-10_UNetDoubleLr/c87bb826-797b-4f37-98c7-d3a5dad2de74.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2024-11-10_UNetDoubleLr/c87bb826-797b-4f37-98c7-d3a5dad2de74.txt` and `README.md` (added in
  commit `551ec61`, renamed in `2b3f496`, reorganized in `074a197`). The log begins with the full 568-line
  `train_gpt2.py` source after the leading `====` line, saved verbatim as `orig_train.py` (`README.md` saved as
  `orig_README.md`). Logged run: PyTorch 2.5.1+cu124, 3000 steps, timed 433.57 s (7.23 min, 145.01 ms/step excluding
  steps 0-9), final val loss 3.2753.
- Recipe: 12 layers (6 encoder + 6 decoder with learnable `skip_weights`), 6 heads of 128, 768 wide, untied
  `wte`/`lm_head` (`lm_head` zero-inited), RMSNorm right after `wte`, RoPE (base 10000), QK RMSNorm, ReLU^2 MLP
  (`c_proj` zero-inited), learnable value residual from block 0 (`lamb`), learnable initial-embedding skip into every
  block (`lambdas`), logit tanh softcap at 30; `CastedLinear` (fp32 master weights cast to bf16 in forward,
  `model.bfloat16()` on embeddings and scalars, no autocast); dense causal SDPA; 524,288 tokens per step (`8 x 64`
  sequences of 1024); 3000 steps (1.57B tokens); doubled LRs: Adam (`wte` lr 0.6, `lm_head` lr 0.008, scalars +
  `skip_weights` lr 0.04, betas (0.9, 0.95)) + distributed Muon (lr 0.04, momentum warmup 0.85 -> 0.95 over 500 steps,
  fused Newton-Schulz polynomial); linear warmdown 900 steps; `torch.compile` (`coordinate_descent_tuning = True`).
  Unseeded. Expected step count here: 3000 steps.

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
5. `model.py`: copies `Rotary`, `apply_rotary_emb`, `CastedLinear`, `CausalSelfAttention`, `MLP`, `Block`, `GPTConfig`,
   and `GPT` unchanged, plus `logits_full()` (all positions, U-Net skips, `30 * tanh(logits / 30)` computed in row chunks
   via `NC.chunked_logits` to avoid 32K whole-window fp32 temporaries) and `load()`. Scoring uses the recipe's dtypes
   (`model.bfloat16()` with fp32 `CastedLinear` weights cast to bf16 at use), with `context = 32768`.
6. Compat fixes: keep `enable_flash_sdp(True)` enabled as fallback alongside `enable_cudnn_sdp(True)` (cuDNN remains
   primary; prevents `No available kernel` if cuDNN SDPA declines a 32,768-token layout).
7. Wrap-around: not reached (3000 x 524,288 = 1.57B < 2.07B tokens in `train/tokens.bin`); the recipe's `advance()`
   already wraps modulo shard count.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was 1024).
   - `batch_size = 16` sequences across 8 GPUs (was `8 * 64 = 512`) and `device_batch_size = 2` sequences per GPU
     (was 64; `2 x 32,768 = 65,536` tokens per GPU, `train_accumulation_steps = 1`). Tokens per optimizer step stay
     `16 x 32,768 = 524,288` (unchanged, 0% change).
   - Full causal attention across all 32,768 positions (`is_causal=True`); RoPE base 10000 and head dim 128 unchanged.
   - Data: contiguous slices of `tokens.bin`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached GPU loss (nats/token) and `clock.total()`
   after `clock.stop()`, and writes all 3000 steps to `<out>/train_curve.jsonl` via `NC.log_train_point` after the
   clocked loop ends.

Validation stays: every 125 steps, 20 x 524,288 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: none.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
