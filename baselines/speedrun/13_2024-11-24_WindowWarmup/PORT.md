# Speedrun #13: 2024-11-24_WindowWarmup (Attention window warmup, 4.66 min), SWE-PreTrain port (32K context lock)

- Record: Attention window warmup (`2024-11-24_WindowWarmup`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #13 (4.66 minutes)
- Date: 2024-11-24 (`11/24/24`)
- Contributors: @fernbear.bsky.social
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/759b8fc (commit `759b8fc`, `records/track_1_short/2024-11-24_WindowWarmup/cf9e4571-c5fc-4323-abf3-a98d862ec6c8.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2024-11-24_WindowWarmup/cf9e4571-c5fc-4323-abf3-a98d862ec6c8.txt` (commit `759b8fc`, reorganized
  in `074a197`). The log begins with the full 578-line trainer source (after the leading `====` line), saved verbatim as
  `orig_train.py`. Logged run: PyTorch 2.6.0.dev20241124+cu124, 1750 steps, timed 279.95 s (4.66 min, 160.89 ms/step
  excluding steps 0-9), final val loss 3.2759.
- Recipe: 12 layers, 6 heads of 128, 768 wide, U-net encoder-decoder skips (`skip_weights`), value residual from layer 0
  (`v1`), RoPE (base 10000), QK RMSNorm, ReLU^2, `CastedLinear` (fp32 master weights cast to bf16 in forward), logit tanh
  softcap at 30; FlexAttention (`create_block_mask`, originally 64K sequence with sliding window warmup 64 -> 1792 in
  chunks of 64); 524,288 tokens per step (8 x 65,536); 1750 steps (917.5M tokens); Adam (`wte` lr 0.6, `lm_head` lr 0.008,
  scalars lr 0.04, betas (0.8, 0.95)) + distributed `Muon` (lr 0.05, momentum warmup 0.85 -> 0.95 over 300 steps); linear
  cooldown 640 steps; bf16 model with fp32 `CastedLinear`, `torch.compile` (`coordinate_descent_tuning = True`). Unseeded.
  Expected step count here: 1750 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir (`os.path.isdir`) and memory-map its
   `tokens.bin` (uint32 Marin ids) as one shard; `DistributedDataLoader` accepts a directory path directly; batching is
   the recipe's own (contiguous tokens per rank, no alignment). Document boundaries in `document_causal_mask` use
   `idx == NC.BOS` (128000) in place of `idx == 50256`. `argparse` for `--data/--out/--seed` is added after
   `Hyperparameters()` (`--seed` accepted and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50304 (128256 is already a multiple of 128).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` triggers final validation and save
   on the next pass.
4. Saving: the last-step `torch.save(logs/<run>/state_step*.pt)` becomes `NC.save_ckpt(_nt.out, ...)` of the model weights.
5. `model.py`: copies the record's model classes; scoring replaces `flex_attention(..., block_mask)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` implementing the identical document-causal mask,
   computes `lm_head` + softcap in row chunks via `NC.chunked_logits` (avoiding 32K whole-window fp32 temporaries),
   restores the recipe's dtypes (bf16 model, fp32 `CastedLinear` weights), and exposes `context = 32768`.
6. Compat fixes: none needed (`torch 2.10.0+cu128` supports `create_block_mask(..., _compile=True)`).
7. Wrap-around: not needed (1750 x 524,288 = 917.5M < 2.07B tokens in `train/tokens.bin`), and `advance()` already wraps.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was `64 * 1024`).
   - `batch_size = 16` sequences across 8 GPUs (was 8), `device_batch_size = 1`, so `train_accumulation_steps = 2` and
     tokens per optimizer step remain `16 x 32,768 = 524,288` (unchanged, 0% change). Validation runs 40 steps of
     `8 x 32,768` = 10,485,760 tokens (unchanged).
   - `attn_blocksize` fixed at `32,768` tokens from step 0; the `64 -> 1792` attention window warmup is disabled. RoPE
     (`Rotary`, base 10000, dim 128) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached GPU loss (nats/token, averaged across the step's
   2 micro-batches) and `clock.total()` after `clock.stop()`, and writes all steps to `<out>/train_curve.jsonl` via
   `NC.log_train_point` after the clocked loop ends.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in `document_causal_mask` (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
