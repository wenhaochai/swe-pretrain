# Speedrun #18: 2025-01-04_SoftCap (Lower logit softcap from 30 to 15, 3.4 min), SWE-PreTrain port (32K context lock)

- Record: Lower logit softcap from 30 to 15 (`2025-01-04_SoftCap`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #18 (3.4 minutes)
- Date: 2025-01-04 (`01/04/25`)
- Contributors: @KoszarskyB
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/45544f5 (commit `45544f5`, `records/track_1_short/2025-01-04_SoftCap/31d6c427-f1f7-4d8a-91be-a67b5dcd13fd.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2025-01-04_SoftCap/31d6c427-f1f7-4d8a-91be-a67b5dcd13fd.txt` (added in commit `45544f5`,
  reorganized in `074a197`). The log begins with the full 558-line trainer source (identical to `train_gpt2.py` at
  `45544f5`), saved verbatim as `orig_train.py`.
  Logged run: PyTorch 2.6.0.dev20241231+cu126, 1390 steps, timed 204.35 s (3.41 min; README table lists 3.4 min,
  148.08 ms/step excluding steps 0-9), final val loss 3.2785.
- Recipe: 12 layers (attention dropped on `layer_idx == 7`), 6 heads of 128, 768 wide, U-net encoder-decoder skip
  connections (`skip_weights`), 3 sparse `ValueEmbedding` tables (`012...012`), half-truncated RoPE (base 1024,
  `max_seq_len=65536`), QK RMSNorm, ReLU^2, `CastedLinear` (fp32 master weights cast to bf16 in forward), logit tanh
  softcap reduced from 30 to 15 (`15 * tanh(logits / 15)`); FlexAttention (`BlockMask.from_kv_blocks`, originally 64K
  sequence with block-wise sliding window warmup 128 -> 1792); 524,288 tokens per step (`8 x 65,536`); 1390 steps
  (728.8M tokens); fused Adam (`embed` + `value_embeds` lr 0.6, `lm_head` lr 0.008, scalars lr 0.04, betas (0.8, 0.95))
  + async-all_gather Muon (lr 0.05, momentum warmup 0.85 -> 0.95 over 300 steps); linear cooldown over last 40% to 0;
  bf16 embeddings, fp32 blocks/head/scalars, `torch.compile` + DDP. Unseeded.
  Expected step count here: 1390 steps.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_load_data_shard` accepts a SWE-PreTrain split dir (`os.path.isdir`) and memory-maps its `tokens.bin`
   (uint32 Marin ids) as one shard; `DistributedDataLoader` accepts a directory path directly and converts numpy uint32
   slices via int64 to `torch.int32`/`torch.int64` on CUDA. Batching is the recipe's own (contiguous tokens per rank,
   no alignment). Document boundaries use `inputs == NC.BOS` (128000) in place of `inputs == 50256`. `argparse` for
   `--data/--out/--seed` is added after `Hyperparameters()` (`--seed` accepted and unused: the record is unseeded).
2. Vocab 128256 (`NC.VOCAB`, already a multiple of 128: `1002 x 128`) in place of 50304.
3. SWE-PreTrain clock: `clock.init(_nt.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around the
   `TRAINING SECTION`. If the budget is spent early, `train_steps = step + 1` triggers final validation and save on the
   next pass.
4. Saving: at `last_step`, rank 0 writes `NC.save_ckpt(_nt.out, ...)` unconditionally (original had `save_checkpoint = False`).
5. `model.py`: copies the record's classes (`CastedLinear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block`,
   `ValueEmbedding`, `GPT`); scoring replaces `flex_attention(..., block_mask)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` implementing the identical document-causal mask,
   evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits` (returning `out[0][None]` for batch 1),
   restores the recipe's dtypes (bf16 embeddings, fp32 blocks/head/scalars), and exposes `context = 32768`.
6. Compat fixes: none needed on `torch 2.10.0+cu128`.
7. Wrap-around: not needed (`1390 x 524,288 = 728.8M < 2.07B` tokens in `train/tokens.bin`), and `advance()` already wraps.
8. 32K lock (`docs/PORTING_32K.md`):
   - `max_device_batch_size = 32768` (`32 * 1024`, was `64 * 1024`), so every training and validation FlexAttention
     sequence is 32,768 tokens.
   - `batch_size = 524,288` tokens per optimizer step is unchanged (`16 x 32,768`, 0% change). Each GPU runs 2
     microbatches of 32,768 tokens per step (`inputs_train.split(micro_bs)`), using `ddp_model.no_sync()` on the first
     microbatch and dividing each microbatch loss by `n_micro = 2` so the step gradient equals the 64K-token mean.
     Validation runs 40 steps of `8 x 32,768` = 10,485,760 tokens (unchanged).
   - `get_sliding_window_blocks` and `sliding_window_num_blocks` are fixed at 32,768 tokens (`256` blocks) from step 0;
     the `128 -> 1792` window warmup is disabled. Half-truncated RoPE (base 1024, `max_seq_len=65536`) is unchanged.
   - Data: contiguous slices of `tokens.bin` with document mask on `NC.BOS`; no token is dropped.
   - Scoring: `model.py` `context = 32768`.
9. Training-loss log: each step accumulates its detached per-token cross-entropy tensor on GPU across the microbatch
   loop and records `(clock.steps(), clock.total())` right after `clock.stop()`; at `last_step` (outside the clock),
   losses are averaged across ranks with one `dist.all_reduce` and rank 0 writes all 1390 steps to
   `<out>/train_curve.jsonl` via `NC.log_train_point`.

Validation stays: every 125 steps, 40 x 262,144 = 10,485,760 tokens of `dev/tokens.bin`, outside the clock; it trains nothing.
GPT-2-tied parts: the document-boundary token id in `create_doc_swc_block_mask` (re-pointed from 50256 to `NC.BOS` = 128000).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
