# Speedrun #86: 2026-05-27_XSARewrite, SWE-PreTrain 32K port

- Record: Algebraic rewrite of XSA, same math faster execution (`2026-05-27_XSARewrite`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #86 (1.266 minutes)
- Date: 2026-05-27 (`05/27/26`)
- Contributors: @aryavohra
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/0016a3c (commit `0016a3c`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commits `0016a3c` ("XSA rewrite") + `003ff3e` ("Update train_gpt.py"), PR #317, by @aryavohra. (README row #86 has no separate `.txt` log link because PR #317 is a pure algebraic optimization of XSA on top of record #85 with identical ML math, waiving the 10-run val-loss p-value check under Rule 2.)
- Files at commit `003ff3e`, saved verbatim here as `orig_train.py` (2,272 lines), `orig_dc_triton_kernels.py` (1,218 lines), `orig_triton_kernels.py` (1,036 lines), and `orig_run.sh` (`torchrun --standalone --nproc_per_node=8 train_gpt.py`).
- Original run: 1,300 steps (1,285 scheduled + 15 extension; `embed`/`lm_head` untied at step 857), `1.266 min` (`75.96 s`) README record.
- Recipe: identical architecture and hyperparameters to record #85 (`2026-05-27-MuddGatedAndDC`, at `1,285 + 15 = 1,300` steps in commit `003ff3e`), except `CausalSelfAttention.forward` rewrites gated XSA from `vn = F.normalize(v, dim=-1, eps=1e-4); y = y - alpha * (y * vn).sum(-1, keepdim=True) * vn` into `dot = (y * v).sum(-1, keepdim=True); denom = v.square().sum(-1, keepdim=True).clamp_min(1e-8); y = y - alpha * (dot / denom) * v` to eliminate the extra `vn` tensor materialization.
- Expected step count here: 1,300 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_MemmapTokens` / `_load_data_shard` memory-map `<data>/{train,dev}/tokens.bin` (`uint32` Marin IDs `< 128256`, read as `int32`) and read `<data>/{train,dev}/offsets.npy` (`int64 [N, 2]`). No new dataset or shard file is created.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0` seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after step 1,300 on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, and `value_embeds` (`5 * 128256 * 768`).
   - `Hyperparameters.bigram_vocab_size` resized proportionally from `50304 * 15 // 2` (`377,280`) to `128256 * 15 // 2` (`961,920`, 120,240 rows/rank across 8 GPUs, `bigram_dim = 768`).
   - `triton_kernels.py`: `CE_KERNEL_VOCAB_SIZE` resized from `50304` to `128256`.
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in the training section (1,300 clocked steps). Compile/kernel warmup (whose weight and optimizer updates are reset to `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`, `_swe_pretrain_save`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0, writing `model.pt` (including the `bigram_sign_table` buffer), `config.json` (architecture, bigram config, YaRN state, dtypes, step count, clocked seconds, val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including MUDD skip connections, pre/post MUDD gates, the record's algebraically rewritten gated XSA (`dot / denom`), plain-PyTorch layer-10 post-only no-DD DC correction (`_dc_postonly_corr_add_base`, `DC_WINDOW = 112`, respecting causal per-document `doc_start` bounds on fixed 64-token query blocks), right-padded per-segment causal SDPA (`NC.doc_causal_sdpa` over `NC.pack_chunk_doc_splits`, isolating `BOS` and post-`EOS` document boundaries while keeping SDPA shape/strides/backend invariant on `causal_check`), paired-head RoPE and interleaving on `[0, 2, 5, 9]`, partial key offset on `[3, 10]`, sign-trick bigram embeddings, bf16 `relu(x @ W1^T)^2 @ W2`, and row-chunked `lm_head + softcap` via `swe_pretrain_common.chunked_logits` (with zero-copy `[None]` batch view for `B = 1`). `context = 32768`, `bos_id = 128000`.
6. Compatibility (`train.py`, `triton_kernels.py`), no change of the algorithm; `dc_triton_kernels.py` is unchanged.
   - Uses `get_kernel('kernels-community/flash-attn3', version=1)` unchanged from the original script (cached offline for `torch 2.10.0+cu128`).
   - `triton_kernels.py`: disables the 250.5 KB shared-memory sigmoid cache (`> 227 KB` H100 per-block cap) and recomputes the identical bf16 sigmoid value from `logits`, uses `int64_t` row offsets, resolves `CUDA_HOME` / `/usr/local/cuda-12.8/include`, and drops unused `logits` from `save_for_backward`.
   - In `GPT.forward` eval mode, `lm_head + softcap + F.cross_entropy` runs in 8,192-row slabs so `[262144, 128256]` fp32 logits are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` cycles over the split (`itertools.cycle`); 1,300 steps consume 456.92M of 2.07B train tokens (~0.22 epochs).
8. 32K lock (`docs/PORTING_32K.md`).
   - `train_max_seq_len = 32768` across all stages (was `896 -> 2048 -> 2048 -> 2048`); `TRAIN_MAX_NUM_DOCS[65536] = 128`.
   - Sessions `> 32,768` tokens are split via `offsets.npy` into consecutive `<= 32,768` chunks (BOS only at actual session starts) and fed through the recipe's `Shard.next_batch` verbatim (every sequence starts at a chunk start and `cu_seqlens` marks every chunk boundary).
   - All main attention windows (`ws_short`, `ws_long`, `ws_post_yarn_ext`) are fixed at `256 * 128 = 32768` tokens from step 0 (`65536` interleaved positions on paired-head layers `[0, 2, 5, 9]`). Partial key offset stays on layers `[3, 10]`. (Layer 10's local DC correction `window = 112` stays at `W = 112` per its `W <= 128` Triton kernel.)
   - `Yarn.reset()` keeps base `1024` and half-truncated dims and applies `self.apply(384, 32768)` at step 0 with no window transitions.
   - Tokens per optimizer step (`sequences_per_gpu * 32768 * 8`, rounded to whole 32K sequences per GPU, `>= 1` per GPU):
     - Stage 0 (steps 0..428, 428 steps): `131,072 -> 262,144` (0.5 -> 1 seq/GPU, **2.00x**, +131,072).
     - Stage 1 (steps 428..857, 429 steps): `262,144 -> 262,144` (1.0 -> 1 seq/GPU, **1.00x**, unchanged).
     - Stage 2 (steps 857..1285, 428 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Extension (steps 1285..1300, 15 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Total across 1,300 steps: `342,753,280 -> 456,916,992` tokens (**1.3331x**, +33.31%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each clocked step records its detached GPU training loss (nats/token) and `clock.total()` after `clock.stop()`; after the training loop ends, losses are all-reduced (`AVG` across 8 ranks) and rank 0 writes all 1,300 steps to `<out>/train_curve.jsonl` via `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
