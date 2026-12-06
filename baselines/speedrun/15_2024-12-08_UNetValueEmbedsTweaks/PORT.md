# Speedrun #15: 2024-12-08_UNetValueEmbedsTweaks (U-net pattern value embeddings, assorted code optimizations, 3.95 min), SWE-PreTrain port (32K context lock)

- Record: U-net pattern value embeddings, assorted code optimizations (`2024-12-08_UNetValueEmbedsTweaks`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #15 (3.95 minutes)
- Date: 2024-12-08 (`12/08/24`)
- Contributors: @leloykun, @YouJiacheng
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/2c4bb7f (commit `2c4bb7f`, `records/track_1_short/2024-12-08_UNetValueEmbedsTweaks`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record directory
  `records/track_1_short/2024-12-08_UNetValueEmbedsTweaks/` (added in commit `2c4bb7f`, merged in `02c6f17`, reorganized in
  `074a197`). All 76 `.txt` logs in that directory begin with the identical 585-line trainer source, saved verbatim as
  `orig_train.py` (from `0069607b-aa90-49fd-9766-4368bcd168c4.txt`). Logged run: PyTorch 2.6.0.dev20241203+cu124, 1480
  steps, timed 236.84 s (3.95 min, 161.12 ms/step excluding steps 0-9), final val loss 3.2773.
- Recipe: 12 layers, 6 heads of 128, 768 wide, U-net encoder-decoder skips (`skip_weights`), U-net mirrored token value
  embeddings (`vte`: `vocab_size x (768 * 6)`, encoder uses `vi[i]`, decoder uses `vi[5 - i]`, mixed with `lambdas`
  `[0.5, 0.5]`), RoPE (base 10000, buffer `inv_freq`), QK RMSNorm, ReLU^2, `CastedLinear` (fp32 master weights cast to bf16
  in forward), logit tanh softcap at 30; FlexAttention (`BlockMask.from_kv_blocks`, originally 64K sequence with sliding
  window warmup 64 -> 1792); 524,288 tokens per step (8 x 65,536); 1480 steps (775.9M tokens); Adam (`wte` + `vte` lr 0.6,
  `lm_head` lr 0.008, scalars lr 0.04, betas (0.8, 0.95)) + async-all_gather `Muon` (lr 0.05, momentum warmup 0.85 -> 0.95
  over 300 steps); linear cooldown 600 steps; bf16 model with fp32 `CastedLinear`, `torch.compile`
  (`coordinate_descent_tuning = True`). Unseeded. Expected step count here: 1480 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir (`Path.is_dir()`) and memory-map its
   `tokens.bin` (uint32 Marin ids) as one shard; `DistributedDataLoader` accepts a directory path directly and converts
   numpy uint32 slices via int64 to `torch.int32`/`torch.int64` on CUDA. Document boundaries use `idx == NC.BOS` (128000)
   in place of `idx == 50256`. `argparse` for `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted
   and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50304 (128256 is already a multiple of 128; `wte`, `vte` of shape
   `128256 x 4608`, and `lm_head` all resize to 128256).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` triggers final validation and save
   on the next pass.
4. Saving: at `last_step` (where `torch.save` was commented out in `orig_train.py`), rank 0 writes `NC.save_ckpt(_nt.out, ...)`.
5. `model.py`: copies the record's model classes; scoring replaces `flex_attention(..., block_mask)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` implementing the identical document-causal mask,
   computes `Rotary` `outer(t.float(), self.inv_freq.float()).cos().bfloat16()` to match `train.py`'s `torch.compile`
   Triton fp32 outer product (eager `torch.outer(int64, bfloat16)` truncates position `t` to bf16 above 256),
   computes `lm_head` + softcap in row chunks via `NC.chunked_logits` (avoiding 32K whole-window fp32 temporaries),
   restores the recipe's dtypes (bf16 model/buffers, fp32 `CastedLinear` weights), and exposes `context = 32768`.
6. Compat fixes:
   - `os.makedirs('logs', exist_ok=True)` before opening `logs/<run_id>.txt` (`orig_train.py` had `os.makedirs(logdir)`
     commented out, which fails in a clean submission directory).
   - Avoid `Path.cwd().glob()` on absolute `--data` directory paths (Python 3.12 rejects non-relative patterns in
     `Path.glob`).
7. Wrap-around: not needed (1480 x 524,288 = 775.9M < 2.07B tokens in `train/tokens.bin`), and `advance()` already wraps.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was `64 * 1024`).
   - `batch_size = 16` sequences across 8 GPUs (was 8), so `train_accumulation_steps = 2` (`B = 1` per FlexAttention call,
     restoring the 2-step gradient accumulation loop with `model.no_sync()` and `/= train_accumulation_steps` used in #14
     and #16 in place of `orig_train.py`'s `assert train_accumulation_steps == 1`) and tokens per optimizer step remain
     `16 x 32,768 = 524,288` (unchanged, 0% change). Validation runs 40 steps of `8 x 32,768` = 10,485,760 tokens
     (unchanged).
   - `sliding_window_size` fixed at `32,768` tokens from step 0; the `64 -> 1792` sliding window warmup is disabled. RoPE
     (`Rotary`, base 10000, dim 128) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 records each step's detached GPU loss (nats/token, averaged across the step's
   2 micro-batches without host sync) and `clock.total()` after `clock.stop()`, and writes all steps to
   `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in the block mask (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
