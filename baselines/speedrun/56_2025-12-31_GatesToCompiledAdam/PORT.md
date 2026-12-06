# Speedrun #56: 2025-12-31_GatesToCompiledAdam, SWE-PreTrain 32K port

- Record: Optimize and compile Adam, increase Adam buffer precision, move gates from Muon to Adam parameter banks (`2025-12-31_GatesToCompiledAdam`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #56 (1.894 minutes)
- Date: 2025-12-31 (`12/31/25`)
- Contributors: @ChrisJMcCormick
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/2e8e165 (commit `2e8e165`, `records/track_1_short/2025-12-31_GatesToCompiledAdam/12-31-gates-to-adam-20stps/219a5f2f-151e-4c56-ab91-3735ae4610b8.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `2e8e165` ("New Record: Move Gates to Adam with float32 state and compiled update, -20 steps (#187)"), PR #187, by `@ChrisJMcCormick`.
- Record log: `records/track_1_short/2025-12-31_GatesToCompiledAdam/12-31-gates-to-adam-20stps/219a5f2f-151e-4c56-ab91-3735ae4610b8.txt`. `orig_train.py` (1,816 lines) is extracted verbatim from the top of that log (byte-identical to `train_gpt.py` at `2e8e165`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1,825 steps (1,785 scheduled + 40 extension), 113.120 s training time in this log (1.894 min record mean across 10 runs, val CE 3.2791).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, 3 value embeddings (`[1, 2, None x 6, 0, 1, 2]`), smear gate, 3->6 skip gate, layer-7 backout, partial key offset on layers `(3, 10)`, `fp32` attention/MLP weights updated by `NorMuon` + compiled `DistAdam` (`fp32` `exp_avg`/`exp_avg_sq` buffers, gate banks moved to Adam, Adam stepped on odd steps, `embed` and `lm_head` untied at step 1,191), FP8 `lm_head`, multi-token prediction (`[1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1]`), asymmetric logit rescale `23 * sigmoid((logits + 5) / 7.5)`.
- Expected step count here: 1,825 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is built.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and the 3 `value_embeds` tables (`128256 * 768` each, divisible by 8 ranks). No other GPT-2-specific tables exist in #56.
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (restored to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, `split_embed`, YaRN state, parameter dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), with right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), out-of-place `k[:, :-1]` partial key shift matching functionalized `torch.compile`, exact `fp32`/`bf16` parameter dtypes, row-chunked `lm_head` + softcap via `NC.chunked_logits`, and `out[0][None]` for batch-1 scoring. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`).
   - Uses `get_kernel("kernels-community/flash-attn3", version=1)` because `kernels 0.19` requires an explicit version and only this FA3 build is cached for `torch 2.10+cu128` on offline compute nodes.
   - Uses `os.environ.get('LOCAL_RANK', 0)` for the startup dummy `.backward()`.
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 16,384 rows.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1,825 steps consume 644.87M of 2.07B train tokens (~0.31 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` (was `2048`); `val_batch_size = 32768 * 8` (1 x 32K sequence/GPU, 40 steps over 10,485,760 dev tokens).
   - Sessions longer than 32,768 tokens are split via `offsets.npy` (`swe_pretrain_common.chunk_offsets`) into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `BOSFinder.next_batch` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_schedule`, `ws_final`, `ws_validate_post_yarn_ext`, `get_ws`) are fixed at `256 * 128 = 32768` tokens from step 0. Partial key offset stays on layers `(3, 10)`.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims (`head_dim // 4`) and applies `self.apply(3, 256)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions. `TrainingManager.get_transition_steps()` tracks batch-size, MTP-length, `split_step`, and extension transitions so all stage graphs are still compiled during warmup outside the clock.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..594): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, +100.0%).
     - Stage 1 (steps 595..1189): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 0.0%).
     - Stage 2 & extension (steps 1190..1824): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.3%).
     - Total tokens over 1,825 steps: `483,655,680 -> 644,874,240` (+33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each rank keeps its detached per-step training loss on GPU (normalized by the effective MTP token weight `sum_k (T - k) * mtp_weights[k]`, giving nats/token without MTP schedule jumps) along with `clock.steps()` and `clock.total()` after `clock.stop()`. After the clocked loop ends, losses are averaged across all 8 ranks via `dist.all_reduce` and rank 0 writes all 1,825 steps to `<out>/train_curve.jsonl` via `NC.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
