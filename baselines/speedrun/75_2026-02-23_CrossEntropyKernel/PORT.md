# Speedrun #75: 2026-02-23_CrossEntropyKernel, SWE-PreTrain 32K port

- Record: Cross Entropy Kernel Optimizations (`2026-02-23_CrossEntropyKernel`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #75 (1.453 minutes)
- Date: 2026-02-23 (`02/23/26`)
- Contributors: @moof2x
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/e3f74f2 (commit `e3f74f2`, `records/track_1_short/2026-02-23_CrossEntropyKernel/1e51be6b-7dd4-41ab-b95d-e57da5814776.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `e3f74f2` ("[New Record] Crossentropy kernel optimizations (-0.9s) (#235)"), PR #235, by @moof2x.
- Record log: `records/track_1_short/2026-02-23_CrossEntropyKernel/1e51be6b-7dd4-41ab-b95d-e57da5814776.txt`. Both `orig_train.py` (2038 lines) and `orig_triton_kernels.py` (877 lines) are extracted verbatim from the top of that record log (`orig_triton_kernels.py` is byte-identical to `e3f74f2`; `orig_train.py` was recorded before an unrelated `run_evals` merge on main). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1490 steps (1450 scheduled + 40 extension), 87.696 s training time in this log (1.453 min record mean; val CE 3.2791 in this log).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, flattened GPT forward with 2-lane partitioned hyperconnections starting at layer 7 (`parallel_start = 7`, `post_lambdas` `[11, 2, 2]`, no post-attention lambdas before layer 7), sparse CPU/Gloo+NCCL bigram hash communication (`5 * vocab_size`), shifted `5 * vocab_size` value embeddings on layers `[1, 2, 8, 9, 10]`, paired-head attention on layers `[0, 2, 5, 9]`, NorMuon (`beta2 = 0.95`) + Adam (stepped on odd steps, `lm_head` and `embed` untied at step 967), FP8 `lm_head` fused into `FusedSoftcappedCrossEntropy` (with `BLOCK_SIZE = 2048` forward and `N_PREDICT` preloaded backward), fused Triton ReLU^2 MLP.
- Expected step count here: 1490 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after the final step on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized from `50304 * 5` (`251,520`) to `128256 * 5` (`641,280`), preserving the recipe's `5 * vocab_size` ratio and 8-GPU sharding divisibility (`80,160` rows/rank).
   - `triton_kernels.py` is unchanged (its Triton CE kernels take `n_cols` dynamically from `logits.shape` and already use `int64` row pointers).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section. Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt`, `config.json` (architecture, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including the 2-lane partitioned hyperconnections from layer 7 onward, shifted value embeddings on layers `[1, 2, 8, 9, 10]` (with `[x[:6], ve[:6]]` gating on non-paired layers and `x[:12]` gating on paired layers), right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), plain bf16 `relu(x @ W1^T)^2 @ W2`, and `NC.chunked_logits` + `ids[0][None]` batch-1 return to avoid duplicating 16.8 GB fp32 logits. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`).
   - `get_kernel("kernels-community/flash-attn3", version=1)` in place of `get_kernel('varunneal/flash-attention-3')` (required by `kernels` 0.19 and cached offline for `torch 2.10+cu128`).
   - In `GPT.forward` eval mode (`not self.training`), `lm_head + softcap + F.cross_entropy` runs in slabs of 8,192 rows so `[262144, 128256]` fp32 logits (134.5 GB per GPU, `> 2^31` elements) are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`), though 1490 steps consume 527.70M of 2.07B train tokens (~0.26 epoch).
8. 32K context lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all training stages (was `896 -> 2048 -> 2048 -> 2048`).
   - Sessions longer than 32,768 tokens are split via `offsets.npy` into consecutive chunks of at most 32,768 tokens (BOS only at actual session starts); `Shard.next_batch` follows the recipe's `Shard.next_batch` logic verbatim over those chunks (every sequence starts at a chunk start, `cu_seqlens` marks every chunk boundary, and `idx` advances unconditionally on each loop iteration).
   - All attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (doubled to `65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset is kept on layers 3 and 10 (`key_offset = [i in (3, 10) ...]`), matching the original long-window layers.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)` at initialization so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Batch size per step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..482, 483 steps): `131,072 -> 262,144` tokens/step (0.5 -> 1 seq/GPU, 2.00x).
     - Stage 1 (steps 483..966, 484 steps): `262,144 -> 262,144` tokens/step (1.0 -> 1 seq/GPU, 1.00x).
     - Stage 2 & extension (steps 967..1489, 523 steps): `393,216 -> 524,288` tokens/step (1.5 -> 2 seq/GPU, +33.33%).
     - Total tokens over 1490 steps: `395,837,440 -> 527,695,872` (+33.31%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`train.py`, `docs/PORTING_32K.md`).
   - Each step keeps the detached training loss (normalized by total MTP target weight to nats/token) on GPU with `(clock.steps(), clock.total())` recorded right after `clock.stop()`. After the clocked loop ends, losses are averaged across all 8 ranks (`dist.all_reduce(..., AVG)`) and rank 0 writes `<out>/train_curve.jsonl` via `swe_pretrain_common.log_train_point`.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
