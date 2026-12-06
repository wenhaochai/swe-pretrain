# Speedrun #48: 2025-12-11_NorMuonOptimsAndFixes (2.170 min), SWE-PreTrain port (32K lock)

- Record: Speed up Muon, additional pre-multiply lambda, reshape matrices, update lr, update NorMuon axis (`2025-12-11_NorMuonOptimsAndFixes`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #48 (2.170 minutes)
- Date: 2025-12-11 (`12/11/25`)
- Contributors: @ChrisJMcCormick
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/b72cabd (commit `b72cabd`, `records/track_1_short/2025-12-11_NorMuonOptimsAndFixes/82edf6be-f343-475d-b93a-47c32acf4de2.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #168, commit `b72cabd` ("New WR: NorMuon variance
  normalization fix and GPU optimizations (#168)"), by `ChrisJMcCormick`.
- Record log: `records/track_1_short/2025-12-11_NorMuonOptimsAndFixes/NorMuon Fixes and PreMul-O - 06113.txt`. Note:
  the root `README.md` table links `82edf6be-f343-475d-b93a-47c32acf4de2.txt`, which `2025-12-11_NorMuonOptimsAndFixes/README.md`
  documents as one of the 4 prior-record (#47) baseline runs (`132.739 s`), whereas the 10 `NorMuon Fixes and PreMul-O - *.txt`
  logs are the actual #48 submission runs (and `b72cabd:train_gpt.py` dropped the top `run_id` definition while leaving
  `run_id: str = run_id`). `orig_train.py` is the exact 1,651-line script printed at the top of `NorMuon Fixes and PreMul-O - 06113.txt`;
  `orig_run.sh` is `run.sh` at `b72cabd` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Logged run: PyTorch `2.10.0.dev20251210+cu126`, Triton `3.6.0`, 2,160 steps (2,120 scheduled + 40 extension) in
  131.157 s (mean 131.211 s over 10 runs; README table 2.170 min), final val loss 3.2757, peak memory 29,816 MiB.
- Recipe: 12 layers with layer 0 skipped (11 active blocks, skipping attention at layer 7; single gated skip `4 -> 7`;
  backout at layer 8; `1.1` residual lambda init), 6 heads of 128, model dim 768, transposed `(3072, 768)` QKVO and MLP
  weight layout (`c_proj.lr_mul = 2.0`), `sa_lambdas[0]` pre-multiplied onto QKV weights and `sa_lambdas[1]` (init `1.0`)
  pre-multiplied onto O weights, `.12...012` value embeddings, 1-position forward smear, sparse attention gate, YaRN
  half-truncated RoPE (base 1024), FP8 `lm_head`, bf16 training CE with `30 * sigmoid(logits / 7.5)` softcap, fused
  `NorMuon` with fixed gate variance reduction axis + split `baddbmm` Polar Express (`lr = 0.023, wd = 1.2`) every step
  + label-ordered hook-overlapped `DistAdam` (`lr = 0.008, wd = 0.0`) on odd steps, batch size schedule `(131,072,
  262,144, 393,216)` + `393,216` extension with LR scaling `(1.0, 1.51, 1.93)`.
- Expected step count here: 2,160 steps (unchanged; speedrun rule has no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_data_generator`, `distributed_data_generator`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}`
   via `swe_pretrain_common` (`uint32` memmap, `BOS_ID = 128000`, BOS-aligned `<= 32,768` chunk batching via `NC.load_chunk_offsets` when `align_to_bos=True`, contiguous slicing when `align_to_bos=False`). Adds `--data`, `--out`, `--seed` CLI arguments (`--seed 0`
   keeps the record's unseeded run; non-zero seeds `torch.manual_seed`). Validation stays (every 250 steps and final step
   on `dev/tokens.bin`, outside the clock; warmup validation runs 4 steps to compile eval).
2. Vocab size: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of `50257` (padded to `50304`).
   No other GPT-2-specific tables exist in #48.
3. Clock: `clock.init(_nt.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each training
   step in the timed training section (warmup and validation stay outside the clock, and warmup resets model, YaRN,
   `NorMuon` buffers and `DistAdam` state dicts before step 0).
4. Checkpoint save: at `last_step`, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) using right-padded
   per-document causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`), `NC.chunked_logits` for row-chunked
   `lm_head` + softcap (avoiding whole-window fp32 logit temporaries at 32K), and exact parameter dtypes (`bf16`
   embeddings/linears, `fp32` QKVO/MLP/scalars cast to `bf16` at use, `fp32` output logits after softcap).
6. Compatibility fixes:
   - Replaces the GH200/H100 device-0 check with `get_kernel("kernels-community/flash-attn3", version=1)` as required by
     `kernels >= 0.19` with the offline HF cache for `torch 2.10.0+cu128` (and avoids initializing CUDA device 0 on
     non-zero ranks before `set_device`).
   - Binds the startup dummy `.backward()` tensor to `LOCAL_RANK` instead of rank 0.
7. Wrap-around: `_swe_pretrain_data_generator` wraps chunk index `idx` (train) / token offset `pos` (eval) to 0 at epoch end (not reached in 2,160 steps: 761.8M < 2.07B
   train tokens).
8. 32K lock:
   - `train_max_seq_len` = 32,768 (was `128 * 16 = 2,048`).
   - Every attention window (`short_bm`, `long_bm`) = 32,768 tokens (`ws_schedule = (256, 256, 256)`, `ws_final = 256`,
     `ws_validate_post_yarn_ext = 256`; `get_ws` returns `(256, 256)` instead of `(ws // 2, ws)`, and warmup passes
     `(256, 256)`).
   - YaRN is fixed at 32K from step 0: `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims
     (`head_dim // 4`) and immediately applies `self.apply(3, 256)` once (from `3 * 128 = 384` to `256 * 128 = 32,768`,
     giving `attn_scale = 0.18898`). `GPT.max_seq_len` is `65,536` so the RoPE buffer covers 2-sequence per-GPU batches
     in stage 2.
   - Data chunking and BOS-aligned packing: sessions longer than 32,768 tokens (via `offsets.npy`) are split into consecutive chunks of at most 32,768 tokens via `NC.load_chunk_offsets` (BOS 128000 only at session starts). When `align_to_bos=True`, `_swe_pretrain_data_generator` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks: every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary (`<= 32,768`), and `idx` advances unconditionally on every loop iteration (matching `BOSFinder`'s exact `(start, end)` token ranges on the chunk stream, including `+1` target lookahead and rank-tail truncation).
   - Tokens per optimizer step: the original `train_bs_schedule` is `(8*2048*8, 16*2048*8, 24*2048*8) = (131,072,
     262,144, 393,216)` (`0.5, 1.0, 1.5 x 32,768` per GPU) with extension `393,216` (`1.5 x 32,768` per GPU). Rounded to
     whole 32,768-token sequences per GPU, at least 1 per GPU (`(1, 1, 2)` sequences/GPU), `train_bs_schedule` becomes
     `(262,144, 262,144, 524,288)` (+100% in stage 0, 0% in stage 1, +33.3% in stage 2) and `train_bs_extension` becomes
     `524,288` (+33.3%). Total tokens over 2,160 steps (707 + 707 + 706 + 40) change from 571.3M (`571,342,848`) to
     761.8M (`761,790,464`, +33.33%). `val_batch_size` is `32,768 * 8 = 262,144` (1 x 32K sequence/GPU, 40 steps for the
     same 10,485,760 val tokens, avoiding a 67 GiB bf16 logit allocation per GPU).
   - Scoring: `model.py` sets `context = 32768`.
9. Training-loss log: records each step's detached training loss tensor on GPU (divided by the local token count to get
   nats/token, since `GPT.forward` uses `reduction="sum"` in training) and the SWE-PreTrain `clock.total()` right after
   `clock.stop()`; after the clocked loop ends, averages across all ranks (`dist.all_reduce(..., ReduceOp.AVG)`) and
   writes `<out>/train_curve.jsonl` on rank 0 via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
