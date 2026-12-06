# Speedrun #32: 2025-09-11_VectSigmoidBFloat16 (2.625 min), SWE-PreTrain port (32K context lock)

- Record: Optimize distributed training, improve skip connection gating, and enhance bfloat16 usage (`2025-09-11_VectSigmoidBFloat16`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #32 (2.625 minutes)
- Date: 2025-09-11 (`09/11/25`)
- Contributors: @bernard24 & AI system hiverge.ai
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/b2307bd (commit `b2307bd`, `records/track_1_short/2025-09-11_VectSigmoidBFloat16/0d0d9882-c34f-4d82-b961-a17d5659c988.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #125, merge commit `b2307bd` (later reorganized in `8ead7fd`),
  by `@bernard24` and `@hiverge.ai`.
- Record log: `records/track_1_short/2025-09-11_VectSigmoidBFloat16/0d0d9882-c34f-4d82-b961-a17d5659c988.txt`.
  `orig_train.py` is the exact 1,642-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh` at
  `b2307bd` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.9.0.dev20250718+cu126`, Triton `3.4.0`, 1,670 steps in 156.100 s (2.602 min; README table
  2.625 min), final val loss 3.2767, peak memory 32,002 MiB.
- Recipe: builds on #31 with vectorized `Muon` (`reduce_scatter_tensor`, batched `newton_schulz_triton`,
  `all_gather_into_tensor`), sigmoid-gated U-net skips (`torch.sigmoid(skip_weights)`, init `-1.5`), bf16 `rotary_cos` /
  `rotary_sin` and bf16 `nn.Linear` weights + `DistAdam` moments (`eps = 1e-8`). 12 layers (skipping MLP at layer 0 and
  attention at layer 7), 6 heads of 128, model dim 768, 3 value embeddings (`012...012`), sparse attention gate, YaRN
  half-truncated RoPE (base 1024), FA3 `flash_attn_varlen_func`, FP8 `lm_head`, `30 * sigmoid(logits / 7.5)` softcap in
  fp32, linear cooldown over the last 50% of 1,670 steps.
- Expected step count here: 1,670 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 125 steps and final step
   on `dev/tokens.bin`, unaligned as in the record, outside the clock; trains nothing).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   GPT-2-tied parts: only `BOS_ID` (`50256` -> `128000`).
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the `TRAINING SECTION` (compile/warmup and validation stay outside the clock, and warmup restores
   `initial_state` before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) copying the
   record's classes (`GPT.setup_yarn` / `apply_yarn(3, 256)` in bf16, sigmoid U-net skips, bf16 embeddings and linears,
   fp32 QKVO/MLP/scalars), using `F.scaled_dot_product_attention` with the dense boolean causal + document
   (`NC.pack_chunk_doc_ids`: BOS and post-EOS boundaries) + 32K window mask, and computing `lm_head` + softcap
   row-chunked via `NC.chunked_logits`.
6. Compatibility fixes:
   - Replaces `from flash_attn_interface import flash_attn_varlen_func` with
     `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface.flash_attn_varlen_func` (the cached
     FA3 build for `torch 2.10.0+cu128` on offline nodes).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0, and creates parent dirs for
     `logfile`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,670 steps:
   875.6M < 2.07B train tokens).
8. 32K lock (`docs/PORTING_32K.md`):
   - `train_max_seq_len = 32768` (was `128 * 16 = 2048`).
   - Attention windows and YaRN: `ws_schedule = (256,)` (was `(3, 7, 11)`), `ws_validate = 256` (was `13`), and both
     `long_bm` and `short_bm` are `ws * block_size = 32,768` tokens from step 0. `GPT.setup_yarn` keeps the recipe's
     RoPE base (`1024`) and half-truncated dims (`head_dim // 4`) in bf16 and immediately applies `self.apply_yarn(3, 256)`
     with `windows = [3, 256]` (`attn_scales[256] = 0.18898`), with no window or YaRN transitions during training.
   - Data chunking and packing: sessions > 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at
     most 32,768 tokens (BOS 128000 only at session starts) and packed into 32,768-token sequences via the recipe's `BOSFinder.next_batch` greedy chunk aligner (`NC.chunk_offsets`) with document boundaries in `cu_seqlens`.
   - Tokens per optimizer step: original `2048 * 24 * 8 = 393,216` tokens/step (`49,152`/GPU = `1.5 x 32,768`). Rounded
     to whole 32,768-token sequences per GPU (`2 x 32,768 = 65,536`/GPU), `train_batch_size = 524,288` tokens/step
     (+33.3%, +131,072 tokens/step; 875.6M total tokens over 1,670 steps vs 656.7M). `val_batch_size = 32,768 * 8 =
     262,144` (`1 x 32,768`/GPU, 40 steps for the same 10,485,760 val tokens).
   - Scoring: `model.py` sets `context = 32768` and computes `lm_head` + softcap row-chunked via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each step's detached summed loss tensor on rank 0 is kept on GPU and divided by
   the step's token count (`targets.numel()`, giving nats/token; the recipe does not all-reduce `train_loss`) after
   `clock.stop()` alongside `(clock.steps(), clock.total())`, then written for all 1,670 steps to
   `<out>/train_curve.jsonl` after the clocked loop via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
