# Speedrun #64: 2026-01-30_MimeticValueOutput, SWE-PreTrain 32K port

- Record: Tuned nonzero Attn V and O init (`2026-01-30_MimeticValueOutput`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #64 (1.630 minutes)
- Date: 2026-01-30 (`01/30/26`)
- Contributors: @srashedll
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/5d2365f (commit `5d2365f`, `records/track_1_short/2026-01-30_MimeticValueOutput/runs/0f262f64-20c4-4268-9ae7-d7440c810abd.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `5d2365f` ("mimetic weight init (#214)"), PR #214, by @srashedll.
- Record log: `records/track_1_short/2026-01-30_MimeticValueOutput/runs/0f262f64-20c4-4268-9ae7-d7440c810abd.txt`. Both `orig_train.py` (1965 lines) and `orig_triton_kernels.py` (532 lines) are extracted verbatim from the top of that record log and match `5d2365f:{train_gpt.py,triton_kernels.py}` byte-for-byte (a later post-merge cleanup `1ee5d10` simplified `mimetic_vo_init` on main, whereas the record runs in `runs/` all executed `5d2365f`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1555 steps (1515 scheduled + 40 extension), 96.559 s training time in this log (1.630 min record mean; val CE 3.2777).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, mimetic V-O initialization (`beta = 0.05`, `noise_std = 0.01`, `V @ O^T approx -beta * I`), paired-head attention on layers `[0, 2, 5, 9]`, 5 untied value embeddings (`ve0..ve4` on layers `[0, 1, 8, 9, 10]`), bigram hash embedding (`5 * vocab_size` rows), partial key offset on `[64:128]` for layers `(3, 10)`, smear gate, 3->6 skip gate, layer-7 backout, unified `NorMuonAndAdam` (Adam on odd steps; `lm_head` untied at step 1011, 55% cooldown), FP8 `lm_head`, fused Triton ReLU^2 MLP and softcapped MTP cross-entropy.
- Expected step count here: 1555 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and the 5 `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`), preserving the recipe's `5 * vocab_size` ratio and 8-GPU sharding divisibility (`80,160` rows/rank).
   - `triton_kernels.py` is unchanged (its Triton CE kernel takes `n_cols` dynamically from `logits.shape` and already uses `int64` row pointers).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), with right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`) in place of `flash_attn_varlen_func`, plain bf16 `relu(x @ W1^T)^2 @ W2` in place of the Triton MLP kernel, `NC.chunked_logits` (4096-row slabs) for `lm_head + softcap`, and `out[None]` for batch 1. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`).
   - Uses `get_kernel("kernels-community/flash-attn3", version=1)` so `kernels 0.19` loads the cached offline FA3 build for torch 2.10 on compute nodes.
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 16,384 rows so `[262144, 128256]` fp32 logits (134.5 GB per GPU, `> 2^31` elements) are never materialized at once.
   - `TrainingManager.get_transition_steps` also checks batch-size and MTP-length transitions so stage boundaries are compiled during the untimed warmup phase even when `ws_long` is constant.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1555 steps consume 550.50M of 2.07B train tokens (~0.27 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` (was `2048`).
   - Sessions longer than 32,768 tokens are split via `swe_pretrain_common.chunk_offsets` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `BOSFinder.next_batch` follows the recipe's `BOSFinder.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_schedule`, `ws_final`, `ws_validate_post_yarn_ext`, and `get_ws` short/long returns) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]` so paired heads also have full 32,768-token causal reach). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` and `YarnPairedHead.reset()` keep the recipe's RoPE base (`1024`) and half-truncated dims and apply `self.apply(3, 256)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (505 steps, `0..504`): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.0x).
     - Stage 1 (505 steps, `505..1009`): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.0x).
     - Stage 2 & extension (545 steps, `1010..1554`): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.33%).
     - Total tokens over 1555 steps: `412,876,800 -> 550,502,400` (+33.33%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`train.py`).
   - Records each step's training loss (weighted mean MTP cross-entropy in nats per token) as a detached GPU tensor outside `clock.stop()` along with `clock.total()`, averages across the 8 ranks after the training loop ends, and writes `<out>/train_curve.jsonl` on rank 0 via `swe_pretrain_common.log_train_point` (one line per step).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
