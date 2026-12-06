# Speedrun #17: 2024-12-17_SparsifyEmbeds (Sparsify value embeddings, improve rotary embeddings, drop an attn layer, 3.57 min), SWE-PreTrain port (32K context lock)

- Record: Sparsify value embeddings, improve rotary embeddings, drop an attn layer (`2024-12-17_SparsifyEmbeds`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #17 (3.57 minutes)
- Date: 2024-12-17 (`12/17/24`)
- Contributors: @YouJiacheng
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/f7b4b6e (commit `f7b4b6e`, `records/track_1_short/2024-12-17_SparsifyEmbeds`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2024-12-17_SparsifyEmbeds/165384d5-5a41-4fba-9b79-8ecc372616ea.txt` (added in commit `f7b4b6e`,
  reorganized in `074a197`). The log begins with the full 628-line trainer source, saved verbatim as `orig_train.py`.
  Logged run: PyTorch 2.6.0.dev20241223+cu126, 1490 steps, timed 213.12 s (3.55 min; README table lists 3.57 min,
  144.00 ms/step excluding steps 0-9), final val loss 3.2794.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, 768 wide, U-net encoder-decoder skip
  connections (`skip_weights`), 3 sparse `ValueEmbedding` tables applied to blocks 0,1,2 and 9,10,11, half-truncated
  RoPE (base 1024, `max_seq_len=65536`), QK RMSNorm, ReLU^2, `CastedLinear` (fp32 master weights cast to bf16 in
  forward), logit tanh softcap at 30; FlexAttention (`BlockMask.from_kv_blocks`, originally 64K sequence with block-wise
  sliding window warmup 64 -> 1792); 524,288 tokens per step (8 x 65,536); 1490 steps (781.2M tokens); Adam (`embed` +
  `value_embeds` lr 0.6, `lm_head` lr 0.008, scalars lr 0.04, betas (0.8, 0.95)) + async-all_gather Muon (lr 0.05,
  momentum warmup 0.85 -> 0.95 over 300 steps); linear cooldown 600 steps; bf16 model with fp32 `CastedLinear`,
  `torch.compile` (`coordinate_descent_tuning = True`, `set_stance(skip_guard_eval_unsafe=True)` from step 5). Unseeded.
  Expected step count here: 1490 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir (`Path.is_dir()`) and memory-map its
   `tokens.bin` (uint32 Marin ids) as one shard; `DistributedDataLoader` handles directory paths directly and converts
   numpy uint32 slices via int64 to `torch.int32`/`torch.int64` on CUDA. Document boundaries use `inputs == NC.BOS`
   (128000) in place of `inputs == 50256`. `argparse` for `--data/--out/--seed` is added after `Hyperparameters()`
   (`--seed` accepted and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50257 (`vocab_size_next_multiple_of(128)` yields 128256 for `lm_head`; `embed`
   and all 3 `ValueEmbedding` tables also have 128256 rows).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `args.num_iterations = step + 1` triggers final validation and save
   on the next pass.
4. Saving: at `last_step` (where `torch.save` was commented out in `orig_train.py`), rank 0 writes `NC.save_ckpt(_nt.out, ...)`.
5. `model.py`: copies the record's classes (`CastedLinear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block` with skipped
   layer-7 attention, `ValueEmbedding`, `GPTConfig`, `GPT`); scoring replaces `flex_attention(..., block_mask)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` implementing the identical document-causal mask,
   evaluates `lm_head` + softcap in chunks via `NC.chunked_logits`, restores the recipe's dtypes (bf16 model, fp32
   `CastedLinear` weights), and exposes `context = 32768`.
6. Compat fixes:
   - `Path("logs").mkdir(parents=True, exist_ok=True)` before opening `logs/<run_id>.txt` (`orig_train.py` had
     `logdir.mkdir` commented out, which fails in a clean submission directory).
   - Avoid `Path.cwd().glob()` on absolute `--data` directory paths (Python 3.12 rejects non-relative patterns in
     `Path.glob`).
7. Wrap-around: not needed (1490 x 524,288 = 781.2M < 2.07B tokens in `train/tokens.bin`), and `advance()` already wraps.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` (`32 * 1024`, was `64 * 1024`).
   - `batch_size = 16` sequences across 8 GPUs (was 8), so `train_accumulation_steps = 2` (`B = 1` per FlexAttention
     call) and tokens per optimizer step remain `16 x 32,768 = 524,288` (unchanged, 0% change). Validation runs 40
     steps of `8 x 32,768` = 10,485,760 tokens (unchanged).
   - `create_doc_swc_block_mask` uses `len(inputs) // BLOCK_SIZE` (= 256 blocks at 32K) instead of the hardcoded 512.
   - Sliding window fixed at 32,768 tokens (`256` blocks) from step 0; the `64 -> 1792` window warmup is disabled.
     Half-truncated RoPE (`Rotary`, base 1024, `max_seq_len=65536`) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 keeps each step's detached GPU training loss (nats/token, averaged across
   the step's 2 micro-batches) and `clock.total()` right after `clock.stop()`, and writes all steps to
   `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in the block mask (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
