# Speedrun #28: 2025-08-23_SparseAttnGate (Sparse attention gate, 2.812 min), SWE-PreTrain port (32K context lock)

- Record: Sparse attention gate (`2025-08-23_SparseAttnGate`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #28 (2.812 minutes)
- Date: 2025-08-23 (`08/23/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/d7e16ad (commit `d7e16ad`, `records/track_1_short/2025-08-23_SparseAttnGate/020630eb-2191-4ba2-9ee4-4cdc94316943.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #117 (merge commit `d7e16ad`, commits `9d9dc96` / `30d8a25`,
  by `@classiclarryd`), record log
  `records/track_1_short/2025-08-23_SparseAttnGate/020630eb-2191-4ba2-9ee4-4cdc94316943.txt`. `orig_train.py` is the
  exact 1,023-line `train_gpt.py` printed at the top of that log.
- Logged run: PyTorch `2.9.0.dev20250713+cu126`, Triton `3.4.0`, 1,695 steps, timed 168.839 s (README table 2.812 min =
  168.72 s mean; logged run 168.938 s, 99.61 ms/step), final val loss 3.2772, peak memory 34,004 MiB.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, model dim 768, **sparse attention gate**
  `sigmoid(self.dampen(x[..., :dim//64]))` per head (`12 -> 6` zero-init `CastedLinear`, optimized by `Muon`), merged
  `qkvo_w` `(4, hdim, dim)`, uniform-shape `(dim, hdim)` MLP parameters (`c_fc.T`, `c_proj`), Triton symmetric matmul
  kernels (`ns_line_1_kernel`, `ns_line_2_kernel`) in `newton_schulz_triton`, constant attention scale `0.12`, U-net
  encoder-decoder skips, 3 sparse `value_embeds` (`012...012`), half-truncated RoPE (base 1024), QK RMSNorm, ReLU^2,
  FP8 `lm_head` (`w_s = 2**-9`, `lr_mul = 1.0`), rescaled shifted sigmoid logit softcap `30 * sigmoid(logits / 7.5)`;
  BOS-aligned training batches + contiguous validation; FlexAttention with long-short document-causal sliding windows
  (originally 48K train sequence, 256K val sequence, block-wise window warmup `128 -> 1792`); `393,216` tokens per step
  (`8 x 49,152`); 1,695 steps (666.5M tokens); compiled `DistAdam` (lr 0.008 with `lr_mul` 75x on embeds, 1.0x on
  `lm_head`, 5x on scalars, betas `(0.8, 0.95)`, eps `1e-10`) + `Muon` (lr 0.05, momentum warmup `0.85 -> 0.95` over 300
  steps); linear cooldown over last 45% (`cooldown_frac = 0.45`) to 0.1x; `torch.compile(model, dynamic=False,
  fullgraph=True)`, 10 untimed warmup steps undone via `initial_state` restore before `t0`. Unseeded.
- Expected step count here: 1,695 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_swe_pretrain_data_generator` / `distributed_data_generator` accept a SWE-PreTrain split dir (`os.path.isdir`) and
   stream `<data>/{train,dev}/{tokens.bin,offsets.npy}` (`uint32` Marin ids). For `align_to_bos=True` (training),
   sessions > 32,768 tokens are split into consecutive `<= 32,768` chunks via `NC.load_chunk_offsets` and aligned via the recipe's `find_batch_starts` logic (every rank slices a contiguous `32,768`-token sequence starting at a chunk boundary); for `align_to_bos=False` (validation), contiguous slices are
   read as in the original. Document boundaries in `create_blockmasks` use Marin `NC.BOS` (128000) and post-`NC.EOS`
   (128001) chunk starts in place of GPT-2's `50256`. `argparse` for `--data/--out/--seed` replaces `DATA_PATH` (`--seed`
   accepted and unused: the record is unseeded).
2. Vocab `128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (`50304` padded).
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. The 10 compile warmup steps before `t0` stay outside the clock and restore `initial_state` before
   training begins, as in the record. If the budget is spent early, `train_steps = step + 1` triggers final validation
   and save on the next pass.
4. Saving: at `last_step`, rank 0 writes `NC.save_ckpt(_nt.out, ...)` unconditionally (original had `save_checkpoint = False`).
5. `model.py`: copies the record's model classes (including `dampen` sparse attention gate and `30 * sigmoid(logits / 7.5)`
   softcap); in eval mode, linear ops run bf16 `F.linear` without FP8, `CausalSelfAttention` replaces
   `flex_attention(..., block_mask, scale=0.12)` with `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>,
   scale=0.12)` implementing the identical document-causal mask, and `lm_head` + softcap runs in row chunks via
   `NC.chunked_logits`. `context = 32768`.
6. Compat fixes:
   - Binds the startup dummy `.backward()` tensor to `cuda:$LOCAL_RANK` instead of rank 0 so non-zero ranks do not
     allocate CUDA contexts on GPU 0.
   - Creates parent dirs `os.makedirs(os.path.dirname(logfile), exist_ok=True)` for `run_id = f'final/{uuid.uuid4()}'`
     (original only created `logs/`, failing on clean submission directories without `logs/final/`).
7. Wrap-around: `_swe_pretrain_data_generator` wraps `pos` to 0 at epoch end (not reached in 1,695 steps:
   888.7M < 2.07B tokens in `train/tokens.bin`).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_seq_len = 32768` (`32 * 1024`, was `48 * 1024 = 49,152`) and `val_seq_len = 32768` (was `4 * 64 * 1024 =
     262,144`).
   - Tokens per step: the original recipe ran `49,152` tokens per GPU (`1.5 x 32,768` sequences per GPU, `393,216`
     tokens/step across 8 GPUs). Rounding to whole 32,768-token sequences per GPU (`round(1.5) = 2`) sets
     `grad_accum_steps = 2 * (8 // world_size)` (`2 x 32,768 = 65,536` tokens/GPU, `16 x 32,768 = 524,288` tokens per
     optimizer step, +33.3% vs `393,216`). Total tokens over 1,695 steps increase from 666.5M to 888.7M (+33.3%).
     Validation runs 40 steps of `8 x 32,768` = 10,485,760 tokens (unchanged).
   - Both long and short block masks in `create_blockmasks` use the full 32,768-token window (`256` blocks, replacing
     `sliding_window_num_blocks // 2` on `short_bm`), and `get_window_size_blocks` is fixed at 32,768 tokens from step 0
     (the `128 -> 1792` window warmup is disabled). Half-truncated RoPE (base 1024) is unchanged.
   - Data: sessions > 32,768 tokens are split into consecutive `<= 32,768` chunks (`offsets.npy`, BOS only at session
     starts) and aligned via `find_batch_starts` over chunk boundaries into contiguous 32,768-token rank slices with document mask.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`): keeps each step's detached loss tensor (`nats / token`, normalized by
   `grad_accum_steps * train_seq_len` since training cross-entropy uses `reduction="sum"`) on the GPU alongside
   `clock.total()` after `clock.stop()`, averages the vector across ranks once after the clocked loop ends, and writes
   `<out>/train_curve.jsonl` on rank 0 via `NC.log_train_point` (one line per step).

Validation stays: every 125 steps, `40 x 262,144 = 10,485,760` tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the BOS/EOT token id in batch alignment and `create_blockmasks` (re-pointed from `50256` to `NC.BOS = 128000` / `NC.EOS = 128001`).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
