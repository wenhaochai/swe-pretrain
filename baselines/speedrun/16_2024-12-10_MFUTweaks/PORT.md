# Speedrun #16: 2024-12-10_MFUTweaks (Split value embeddings, block sliding window, separate block mask, 3.80 min), SWE-PreTrain port (32K context lock)

- Record: Split value embeddings, block sliding window, separate block mask (`2024-12-10_MFUTweaks`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #16 (3.80 minutes)
- Date: 2024-12-10 (`12/10/24`)
- Contributors: @YouJiacheng
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/b6e0ae8 (commit `b6e0ae8`, `records/track_1_short/2024-12-10_MFUTweaks`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record directory
  `records/track_1_short/2024-12-10_MFUTweaks/` (added in commit `b6e0ae8`, reorganized in `074a197`). All 40 `.txt` logs
  in that directory begin with the identical 611-line trainer source (byte-identical to `b6e0ae8:train_gpt2.py`), saved
  verbatim as `orig_train.py` (from `04df8c70-2462-4b6c-9e49-c7589b321a81.txt`). Logged run: PyTorch
  2.6.0.dev20241203+cu124, 1480 steps, timed 231.45 s (3.86 min in `04df8c70`; README table lists 3.80 min, 157.45 ms/step
  excluding steps 0-9), final val loss 3.2756.
- Recipe: 12 layers, 6 heads of 128, 768 wide, U-net encoder-decoder skips (`skip_weights`), 6 split `ValueEmbedding`
  tables (`ve += reversed(ve)` across 12 layers), RoPE (base 10000, buffer `inv_freq`), QK RMSNorm, ReLU^2, `CastedLinear`
  (fp32 master weights cast to bf16 in forward), logit tanh softcap at 30; FlexAttention (`BlockMask.from_kv_blocks` with
  separate partial/full block masks, `enable_gqa=True`, originally 64K sequence with block-wise sliding window warmup
  64 -> 1792); 524,288 tokens per step (8 x 65,536); 1480 steps (775.9M tokens); Adam (`embed` + `value_embeds` lr 0.6,
  `lm_head` lr 0.008, scalars lr 0.04, betas (0.8, 0.95)) + async-all_gather `Muon` (lr 0.05, momentum warmup 0.85 -> 0.95
  over 300 steps); linear cooldown 600 steps; bf16 model with fp32 `CastedLinear`, `torch.compile`
  (`coordinate_descent_tuning = True`, `set_stance(skip_guard_eval_unsafe=True)` from step 5). Unseeded.
  Expected step count here: 1480 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir (`Path.is_dir()`) and memory-map its
   `tokens.bin` (uint32 Marin ids) as one shard; `DistributedDataLoader` accepts a directory path directly and converts
   numpy uint32 slices via int64 to `torch.int32`/`torch.int64` on CUDA. Document boundaries use `inputs == NC.BOS`
   (128000) in place of `inputs == 50256`. `argparse` for `--data/--out/--seed` is added after `Hyperparameters()`
   (`--seed` accepted and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50304 (128256 is already a multiple of 128; `embed`, all 6 `ValueEmbedding`
   tables, and `lm_head` resize to 128256).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group` and `dist.barrier()`, `clock.start()` /
   `clock.stop()` around the `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` triggers
   final validation and save on the next pass.
4. Saving: the last-step `torch.save(logs/<run>/state_step*.pt)` becomes `NC.save_ckpt(_nt.out, ...)` of the model weights.
5. `model.py`: copies the record's model classes; scoring replaces `flex_attention(..., block_mask, enable_gqa=True)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` implementing the identical document-causal mask,
   computes `Rotary` `outer(t.float(), self.inv_freq.float()).cos().bfloat16()` to match `train.py`'s `torch.compile`
   Triton fp32 outer product (eager `torch.outer(int64, bfloat16)` truncates position `t` to bf16 above 256),
   computes `lm_head` + softcap in row chunks via `NC.chunked_logits` (avoiding 32K whole-window fp32 temporaries),
   restores the recipe's dtypes (bf16 model/buffers, fp32 `CastedLinear` weights), and exposes `context = 32768`.
6. Compat fixes:
   - `logdir.mkdir(parents=True, exist_ok=True)` (`orig_train.py` omitted `parents=True`, which fails in a clean submission
     directory without `logs/`).
   - Avoid `Path.cwd().glob()` on absolute `--data` directory paths (Python 3.12 rejects non-relative patterns in
     `Path.glob`).
7. Wrap-around: not needed (1480 x 524,288 = 775.9M < 2.07B tokens in `train/tokens.bin`), and `advance()` already wraps.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was `64 * 1024`).
   - `batch_size = 16` sequences across 8 GPUs (was 8), so `train_accumulation_steps = 2` (`B = 1` per FlexAttention call)
     and tokens per optimizer step remain `16 x 32,768 = 524,288` (unchanged, 0% change). Validation runs 40 steps of
     `8 x 32,768` = 10,485,760 tokens (unchanged).
   - `create_doc_swc_block_mask` uses `len(inputs) // BLOCK_SIZE` (= 256 blocks at 32K) instead of the hardcoded 512.
   - Sliding window fixed at 32,768 tokens (`256` blocks) from step 0; the `64 -> 1792` block window warmup is disabled.
     RoPE (`Rotary`, base 10000, dim 128) is unchanged.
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
