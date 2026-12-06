# Speedrun #20: 2025-01-16_Sub3Min (Merged QKV, long-short attention, attention scale, lower Adam eps, batched Muon, 2.992 min), SWE-PreTrain port (32K context lock)

- Record: Merged QKV weights, long-short attention, attention scale, lower Adam epsilon, batched Muon (`2025-01-16_Sub3Min`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #20 (2.992 minutes)
- Date: 2025-01-16 (`01/16/25`)
- Contributors: @leloykun, @fernbear.bsky.social, @YouJiacheng, @brendanh0gan, @scottjmaddox, @Grad62304977
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/6ff14a3 (commit `6ff14a3`, `records/track_1_short/2025-01-16_Sub3Min/1d3bd93b-a69e-4118-aeb8-8184239d7566.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2025-01-16_Sub3Min/1d3bd93b-a69e-4118-aeb8-8184239d7566.txt` (added in commit `6ff14a3`,
  reorganized in `074a197`). The log begins with the full 619-line trainer source (identical to `train_gpt.py` at
  `6ff14a3`), saved verbatim as `orig_train.py`.
  Logged run: PyTorch 2.7.0.dev20250110+cu126, 1393 steps, timed 179.53 s (2.992 min, 129.81 ms/step excluding steps
  0-9), final val loss 3.2785.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, 768 wide, merged QKV (`qkv_w`, shape
  `[3, 768, 768]` optimized via batched 3D Muon), constant attention scale `0.12`, U-net encoder-decoder skips, 3 sparse
  `ValueEmbedding` tables (`012...012`), half-truncated RoPE (base 1024, `max_seq_len=65536`), QK RMSNorm, ReLU^2, FP8
  `lm_head` (`torch._scaled_mm` custom op in training with `x_s=2.0, w_s=32.0, grad_s=2.0**29`; `self.lm_head(x)` in
  eval), shifted sigmoid logit softcap `30 * sigmoid(logits.float() / 7.5)`; FlexAttention with long-short
  document-causal sliding windows (originally 64K sequence, block-wise window warmup 128 -> 1792); 524,288 tokens per
  step (`8 x 65,536`); 1393 steps (730.3M tokens); fused Adam (`lm_head` lr 0.008, embeds lr 0.6, scalars lr 0.04,
  betas (0.8, 0.95), eps 1e-10) + batched `all_gather_into_tensor` Muon (lr 0.05, momentum warmup 0.85 -> 0.95 over 300
  steps); linear cooldown over last 40% to 0.1x; bf16 embeddings, fp32 blocks/head/scalars, manual gradient `all_reduce`,
  `torch.compile` (`coordinate_descent_tuning = True`). Unseeded.
  Expected step count here: 1393 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_load_data_shard` accepts a SWE-PreTrain split dir (`Path.is_dir()`) and memory-maps its `tokens.bin`
   (uint32 Marin ids); `distributed_data_generator` accepts a directory path directly and converts numpy uint32 slices
   via int64 to `torch.int32`/`torch.int64` on CUDA. Batching is the recipe's own (contiguous tokens per rank, no
   alignment). Document boundaries use `input_seq == NC.BOS` (128000) in place of `50256`. `argparse` for
   `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of 50257 (`next_multiple_of_n(128256, n=128)` = 128256, a multiple of 128 and 16
   for `torch._scaled_mm` FP8 `lm_head`).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `train_steps = step + 1` triggers final validation and save on the
   next pass.
4. Saving: at `last_step`, rank 0 writes `NC.save_ckpt(_nt.out, ...)` unconditionally (original had `save_checkpoint = False`).
5. `model.py`: copies the record's model classes; in eval mode (`self.training == False`) GPT already runs
   `self.lm_head(x)` without FP8, and `CausalSelfAttention` replaces `flex_attention(..., block_mask, scale=0.12)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>, scale=0.12)` implementing the identical
   document-causal mask. Evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits` (returning `out[0][None]`
   for batch 1), restores the recipe's dtypes (bf16 embeddings, fp32 blocks/head/scalars), and exposes
   `context = 32768`.
6. Compat fixes:
   - Avoid `Path.cwd().glob()` on absolute `--data` directory paths (Python 3.12 rejects non-relative patterns in
     `Path.glob`).
   - In `@mm_backward_op.register_fake`, return `w_f8.T.contiguous().T.to(torch.float32)` so the fake tensor stride
     matches the transposed `grad_w` returned by `mm_backward_op` (enforced by PyTorch >= 2.8 custom_op verification;
     identical to upstream commit `587b45f`).
7. Wrap-around: `itertools.cycle(files)` wraps cleanly across `tokens.bin` (not reached in 1393 steps: 730.3M < 2.07B
   tokens in `train/tokens.bin`).
8. 32K lock (`docs/PORTING_32K.md`):
   - `seq_len = 32768` (`32 * 1024`, was `64 * 1024`).
   - `batch_size = 524,288` tokens per optimizer step is unchanged (`16 x 32,768`, 0% change). `inputs.split(args.seq_len)`
     splits each rank's 65,536-token slice into 2 microbatches of 32,768 tokens; dividing each microbatch loss by
     `n_micro = 2` keeps both the step gradient and the `grad_s = 2**29` FP8 backward scale identical to a 65,536-token
     sequence. Validation runs 40 steps of `8 x 32,768` = 10,485,760 tokens (unchanged).
   - Both long and short block masks in `create_doc_swc_block_masks` use the full 32,768-token window (`256` blocks,
     replacing `sliding_window_num_blocks // 2` on `short_bm`), and `window_size` is fixed at `args.seq_len` from step 0
     (the `128 -> 1792` window warmup is disabled). Half-truncated RoPE (base 1024, `max_seq_len=65536`) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log: each step accumulates its detached per-token cross-entropy tensor on GPU across the microbatch
   loop and records `(clock.steps(), clock.total())` right after `clock.stop()`; at `last_step` (outside the clock),
   losses are averaged across ranks with one `dist.all_reduce` and rank 0 writes all 1393 steps to
   `<out>/train_curve.jsonl` via `NC.log_train_point`.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in `GPT.forward` (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
