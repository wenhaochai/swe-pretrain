# Speedrun #36: 2025-09-23_MuonCustomSizing (2.495 min), SWE-PreTrain port (32K lock)

- Record: MuonCustomSizing, perform mlp and attn reduce scatter in shared call (`2025-09-23_MuonCustomSizing`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #36 (2.495 minutes)
- Date: 2025-09-23 (`09/23/25`)
- Contributors: @classiclarryd
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/c16617b (commit `c16617b`, `records/track_1_short/2025-09-23_MuonCustomSizing/b067b4ac-72a6-4436-a6f8-ea51c1efeef3.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #132, merge commit `c16617b` (later folder-renamed in
  `8ead7fd`), by `@classiclarryd`.
- Record log: `records/track_1_short/2025-09-23_MuonCustomSizing/b067b4ac-72a6-4436-a6f8-ea51c1efeef3.txt`.
  `orig_train.py` is the exact 1,420-line `train_gpt.py` printed at the top of that log; `orig_run.sh` is `run.sh`
  (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: 1,680 steps (`num_iterations = 1640` + `iteration_extension = 40`) in 149.684 s (2.495 min; 149.775 s
  after final val), final val loss 3.2792, peak memory 30,760 MiB.
- Recipe: stores `qkvo_w` in shape `(hdim, 4 * dim)` matching MLP matrices `(dim, 4 * dim)` and groups Muon parameters
  into `[1, 10, 16, 16]` (`smear_gate`, `attn_gate`, `10 attn + 6 mlp`, `16 mlp`) so attention and MLP gradients share
  8-GPU `reduce_scatter_tensor` calls without zero-padding on the large matrices (reshaping attention chunks back to
  `(4 * chunk, hdim, dim)` before Triton Newton-Schulz). Also moves `attn_gate` weights from `DistAdam` (`blocks`
  2D filter previously included `attn_gate`, now explicitly `gate_params` in `Muon`).
- Expected step count here: 1,680 steps (unchanged; speedrun rule has no wall-clock cap).

## 32K context lock (`docs/PORTING_32K.md`)

- `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
- Every attention window (`ws_short`, `ws_long`) = 32,768 tokens (`ws = 256` with `block_size = 128`;
  `ws_schedule = (256,)`, `ws_validate = 256`, `ws_long_validate = 256`; `get_ws` and warmup pass `(256, 256)` instead
  of `(ws // 2, ws)`).
- YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps RoPE base `1024` and half-truncated dims (`head_dim // 4`) and
  immediately applies `self.apply(3, 256)` once (`attn_scale = 0.18898`).
- Data chunking and packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks
  of at most 32,768 tokens (BOS 128000 only at session starts); chunks are greedily packed per rank via the recipe's `BOSFinder.next_batch` aligner (`NC.chunk_offsets`) with `cu_seqlens` marking every chunk boundary (`<= 32,768`).
- Tokens per optimizer step: `2048 * 24 * 8 = 393,216` tokens/step (`49,152`/GPU = `1.5 x 32,768`) rounded to `2 x 32,768
  = 65,536`/GPU, giving `train_batch_size = 524,288` tokens/step (+33.3%, +131,072 tokens/step; 880.8M total tokens over
  1,680 steps vs 660.6M). `val_batch_size = 32,768 * 8 = 262,144` (`1 x 32,768`/GPU, 40 steps for 10,485,760 val tokens).
- Scoring: `model.py` sets `context = 32768` and uses `NC.chunked_logits` for the output head and softcap.

## Other port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`). Adds `--data`, `--out`, `--seed` CLI arguments. Validation
   stays (every 125 steps and final step on `dev/tokens.bin`, outside the clock).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #36.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) matching #36's
   `(hdim, 4 * dim)` `qkvo_w` layout, dropped layer-0 loop, SDPA document-causal mask (`NC.pack_chunk_doc_ids`: BOS and
   post-EOS boundaries), exact parameter dtypes, and `NC.chunked_logits`.
6. Compatibility fixes:
   - Replaces `from flash_attn_interface import flash_attn_varlen_func` with
     `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface.flash_attn_varlen_func`.
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` and creates parent dirs for `logs/<uuid>.txt`.
7. Wrap-around: `_swe_pretrain_data_generator` wraps `idx` / `pos` to 0 at epoch end (not reached in 1,680 steps:
   880.8M < 2.07B train tokens).
8. 32K lock: documented in the section above.
9. Training-loss log: records each step's detached training loss (`nats/token`) and `clock.total()` on GPU without
   in-loop synchronization, averages the 1D step-loss vector across ranks after the loop ends, and writes all 1,680
   lines to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
