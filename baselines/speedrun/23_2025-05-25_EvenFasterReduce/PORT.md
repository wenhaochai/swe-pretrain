# Speedrun #23: 2025-05-25_EvenFasterReduce (Overlap computation and gradient communication, 2.979 min), SWE-PreTrain port (32K context lock)

- Record: Overlap computation and gradient communication (`2025-05-25_EvenFasterReduce`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #23 (2.979 minutes)
- Date: 2025-05-25 (`05/25/25`)
- Contributors: @ryanyang0
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/16648e0 (commit `16648e0`, `records/track_1_short/2025-05-25_EvenFasterReduce/6ae86d05-5cb2-4e40-a512-63246fd08e45.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2025-05-25_EvenFasterReduce/6ae86d05-5cb2-4e40-a512-63246fd08e45.txt` (added in commit `16648e0`,
  reorganized in `074a197`). The 729-line trainer source at the top of the log is saved verbatim as `orig_train.py`.
  Logged run: PyTorch 2.8.0.dev20250524+cu126, 1770 steps, timed 178.72 s (2.979 min, 100.97 ms/step), final val loss
  3.2782.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, 768 wide, merged QKV (`qkv_w`), constant
  attention scale `0.12`, U-net encoder-decoder skips (`skip_weights`), 3 sparse `value_embeds` (0,1,2 and 9,10,11),
  half-truncated RoPE (base 1024), QK RMSNorm, ReLU^2, FP8 `lm_head` (`torch._scaled_mm` custom op in training with
  `x_s=sqrt(dim)/448, w_s=24/448, grad_s=1/448`; `F.linear` in eval), shifted sigmoid logit softcap
  `30 * sigmoid(logits / (7.5 * sqrt(dim)))` with `reduction='sum'` in training (`'mean'` in eval); FlexAttention with
  long-short document-causal sliding windows (originally 48K train sequence, 256K val sequence, block-wise window
  warmup 128 -> 1792); 393,216 tokens per step (`8 x 49,152`); 1770 steps (696.0M tokens); fused `Adam` (`lm_head` lr
  0.22, embeds lr 0.6, scalars lr 0.04, betas (0.8, 0.95), eps 1e-10) + async-all_gather `Muon` (lr 0.05, momentum
  warmup 0.85 -> 0.95 over 300 steps) with overlapped communication via `register_post_accumulate_grad_hook` on ~25 MiB
  parameter buckets (`dist.all_reduce` / `dist.all_reduce_coalesced` async); linear cooldown over last 40% to 0.1x;
  bf16 embeddings, fp32 blocks/head/scalars, `torch.compile(dynamic=False)`, 10 untimed compile warmup steps on random
  tokens undone via `initial_state` restore before `t0`. Unseeded. Expected step count here: 1770 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_load_data_shard` accepts a SWE-PreTrain split dir (`Path.is_dir()`) and memory-maps its `tokens.bin`
   (uint32 Marin ids); `distributed_data_generator` accepts a directory path directly and converts numpy uint32 slices
   via int64 to `torch.int32`/`torch.int64` on CUDA. Batching is the recipe's own (contiguous tokens per rank, no BOS
   alignment). Document boundaries in `create_blockmasks` use `input_seq == NC.BOS` (128000) in place of `50256`.
   `argparse` for `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted and unused: the record is
   unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of `50257` (`next_multiple_of_n(128256, n=128) = 128256` for `lm_head`; 128256 is
   already a multiple of 128 and 16 for `torch._scaled_mm`; each bf16 embedding table is 187.9 MiB > 25 MiB and stays
   in its own single-tensor `dist.all_reduce` bucket).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. The 10 compile warmup steps before `t0` stay outside the clock and restore `initial_state`
   before training begins, as in the record. If the budget is spent early, `train_steps = step + 1` triggers final
   validation and save on the next pass.
4. Saving: at `last_step`, rank 0 writes `NC.save_ckpt(_nt.out, ...)` unconditionally (original had `save_checkpoint = False`).
5. `model.py`: copies the record's model classes; in eval mode (`self.training == False`), `CastedLinear` runs
   `F.linear(x, self.weight.type_as(x))` without FP8, `CausalSelfAttention` replaces
   `flex_attention(..., block_mask, scale=0.12)` with `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>,
   scale=0.12)` implementing the identical document-causal mask, and `NC.chunked_logits` computes the `lm_head` +
   sigmoid softcap in row chunks to avoid 32K fp32 temporary OOMs. Restores the recipe's dtypes (bf16 embeddings, fp32
   blocks/head/scalars), with `context = 32768`.
6. Compat fixes: none needed on `torch 2.10.0+cu128`.
7. Wrap-around: `itertools.cycle(files)` wraps cleanly across `tokens.bin` (not reached in 1770 steps: 928.0M < 2.07B
   tokens in `train/tokens.bin`).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_seq_len = 32768` (`32 * 1024`, was `48 * 1024 = 49,152`) and `val_seq_len = 32768` (was `4 * 64 * 1024 = 262,144`).
   - Tokens per step: the original recipe ran `49,152` tokens per GPU (`1.5 x 32,768` sequences per GPU, `393,216`
     tokens/step across 8 GPUs). Rounding to whole 32,768-token sequences per GPU (`round(1.5) = 2`) sets
     `grad_accum_steps = 2` (`2 x 32,768 = 65,536` tokens/GPU, `16 x 32,768 = 524,288` tokens per optimizer step,
     +33.3% from 393,216), gating `_gradient_hook` via `sync_gradients` so overlapped async bucket reduction fires on
     the final accumulation micro-step (equivalent to `DDP.no_sync()` on intermediate micro-steps). Total tokens over
     1770 steps increase from 696.0M to 928.0M (+33.3%). Validation runs 40 steps of `8 x 32,768` = 10,485,760 tokens
     (unchanged).
   - Both long and short block masks in `create_blockmasks` use the full 32,768-token window (`256` blocks, replacing
     `sliding_window_num_blocks // 2` on `short_bm`), and `get_window_size_blocks` is fixed at 32,768 tokens from step 0
     (the `128 -> 1792` window warmup is disabled). Half-truncated RoPE (base 1024) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): each step records detached per-token training loss (`sum` over micro-steps
   divided by `grad_accum_steps * train_seq_len`) on GPU along with `clock.steps()` and `clock.total()`; after the
   clocked loop ends, losses are averaged across ranks (`dist.all_reduce(..., AVG)`) and written on rank 0 to
   `<out>/train_curve.jsonl` via `NC.log_train_point`.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in `create_blockmasks` (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
