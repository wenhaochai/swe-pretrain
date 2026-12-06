# Speedrun #25: 2025-07-13_UpgradeTorch190 (Upgrade PyTorch to 2.9.0.dev20250713+cu126, 2.896 min), SWE-PreTrain port (32K context lock)

- Record: Upgrade PyTorch to 2.9.0.dev20250713+cu126 (`2025-07-13_UpgradeTorch190`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #25 (2.896 minutes)
- Date: 2025-07-13 (`07/13/25`)
- Contributors: @kellerjordan0
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/86f3ec4 (commit `86f3ec4`, `records/track_1_short/2025-07-13_UpgradeTorch190/692f80e0-5e64-4819-97d4-0dc83b7106b9.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `86f3ec4` (reorganized in `074a197`), record log
  `records/track_1_short/2025-07-13_UpgradeTorch190/692f80e0-5e64-4819-97d4-0dc83b7106b9.txt`. The 752-line trainer
  source at the top of the log is byte-identical to `train_gpt.py` at `86f3ec4` and is saved as `orig_train.py`.
  Logged run: PyTorch 2.9.0.dev20250713+cu126, 1770 steps, timed 173.79 s (2.896 min, 98.19 ms/step), final val loss
  3.2794.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, 768 wide, merged QKV (`qkv_w`), constant
  attention scale `0.12`, U-net encoder-decoder skips, 3 sparse `value_embeds` (0,1,2 and 9,10,11), half-truncated RoPE
  (base 1024), QK RMSNorm, ReLU^2, FP8 `lm_head` (`torch._scaled_mm` custom op in training; `F.linear` in eval),
  shifted sigmoid logit softcap `30 * sigmoid(logits / (7.5 * sqrt(dim)))`; FlexAttention with long-short document-causal
  sliding windows (originally 48K train sequence, 256K val sequence, block-wise window warmup 128 -> 1792); 393,216
  tokens per step (`8 x 49,152`); 1770 steps (696.0M tokens); `DistAdam` (reduce_scatter_tensor + all_gather_into_tensor,
  base lr 0.008 with `lr_mul` 75x on embeds, 27.5x on `lm_head`, 5x on scalars, betas (0.8, 0.95), eps 1e-10) +
  `reduce_scatter` `Muon` (lr 0.05, momentum warmup 0.85 -> 0.95 over 300 steps); linear cooldown over last 40% to 0.1x;
  bf16 embeddings, fp32 blocks/head/scalars, `torch.compile(dynamic=False)`, 20 untimed compile/profile warmup steps
  undone via `initial_state` restore before `t0`. Unseeded. Expected step count here: 1770 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_load_data_shard` accepts a SWE-PreTrain split dir (`Path.is_dir()`) and memory-maps its `tokens.bin`
   (uint32 Marin ids); `distributed_data_generator` accepts a directory path directly and converts numpy uint32 slices
   via int64 to `torch.int32`/`torch.int64` on CUDA. Batching is the recipe's own (contiguous tokens per rank, no BOS
   alignment). Document boundaries in `create_blockmasks` use `input_seq == NC.BOS` (128000) in place of `50256`.
   `argparse` for `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted and unused: the record is
   unseeded).
2. Vocab 128256 (`NC.VOCAB`) in place of `next_multiple_of_n(50257, n=128)` (50304). 128256 is a multiple of 128 (and 16
   for `torch._scaled_mm` FP8 `lm_head`, and 8 for `DistAdam` `reduce_scatter_tensor` sharding).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. The 20 compile/profile warmup steps before `t0` stay outside the clock and restore `initial_state`
   before training begins, as in the record. If the budget is spent early, `train_steps = step + 1` triggers final
   validation and save on the next pass.
4. Saving: at `last_step`, rank 0 writes `NC.save_ckpt(_nt.out, ...)` unconditionally (original had `save_checkpoint = False`).
5. `model.py`: copies the record's model classes; in eval mode (`self.training == False`), `CastedLinear` already uses
   `F.linear(x, self.weight.type_as(x))` without FP8, and `CausalSelfAttention` replaces
   `flex_attention(..., block_mask, scale=0.12)` with `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>,
   scale=0.12)` implementing the identical document-causal mask. Evaluates `lm_head` + softcap in row chunks via
   `NC.chunked_logits`, restores the recipe's dtypes (bf16 embeddings, fp32 blocks/head/scalars) and `scalars` padding
   length, with `context = 32768`.
6. Compat fixes: none needed on `torch 2.10.0+cu128` (`@torch.library.custom_op`, `torch._scaled_mm`, `BlockMask.from_kv_blocks`,
   `reduce_scatter_tensor`, and `torch.futures.collect_all` are all supported).
7. Wrap-around: `itertools.cycle(files)` wraps cleanly across `tokens.bin` (not reached in 1770 steps: 928.0M < 2.07B
   tokens in `train/tokens.bin`).
8. 32K lock (`docs/PORTING_32K.md`):
   - `seq_len = 32768` (`32 * 1024`, was `48 * 1024 = 49,152`) and `val_seq_len = 32768` (was `4 * 64 * 1024 = 262,144`;
     256K x 128K fp32 logits would also OOM 80 GB HBM at 134.5 GiB).
   - Tokens per step: the original recipe ran `49,152` tokens per GPU (`1.5 x 32,768` sequences per GPU, `393,216`
     tokens/step across 8 GPUs). Rounding to whole 32,768-token sequences per GPU (`round(1.5) = 2`) sets
     `grad_accum_steps = 2` (`2 x 32,768 = 65,536` tokens/GPU, `16 x 32,768 = 524,288` tokens per optimizer step,
     +33.3% from 393,216). Total tokens over 1770 steps increase from 696.0M to 928.0M (+33.3%). Validation runs 40
     steps of `8 x 32,768` = 10,485,760 tokens (unchanged).
   - Both long and short block masks in `create_blockmasks` use the full 32,768-token window (`256` blocks, replacing
     `sliding_window_num_blocks // 2` on `short_bm`), and `get_window_size_blocks` is fixed at 32,768 tokens from step 0
     (the `128 -> 1792` window warmup is disabled). Half-truncated RoPE (base 1024) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 keeps each step's detached GPU training loss converted from `reduction='sum'`
   to nats/token (`sum(_micro_losses) / (grad_accum_steps * seq_len)`) and `clock.total()` right after `clock.stop()`,
   and writes all steps to `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in `create_blockmasks` (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
