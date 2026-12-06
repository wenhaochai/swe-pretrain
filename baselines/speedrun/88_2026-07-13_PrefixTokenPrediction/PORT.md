# Speedrun #88: 2026-07-13_PrefixTokenPrediction, SWE-PreTrain 32K port

- Record: Prefix token prediction auxiliary loss (`2026-07-13_PrefixTokenPrediction`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #88 (1.243 minutes)
- Date: 2026-07-13 (`07/13/26`)
- Contributors: @jvarho
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/7850239 (commit `7850239`, `records/track_1_short/2026-07-13_PrefixTokenPrediction/prefix-1375/1b20ccf2-cb2f-4b6b-bc8a-2d9cd146f549.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, PR #337 (merged in `7850239`, tidied in `ab8cf2d`), by @jvarho.
- Record log: `records/track_1_short/2026-07-13_PrefixTokenPrediction/prefix-1375/1b20ccf2-cb2f-4b6b-bc8a-2d9cd146f549.txt`
  (and `prefix-1375-8x/`, which embeds byte-identical `train_gpt.py` and `triton_kernels.py`). Both `orig_train.py`
  (2,221 lines) and `orig_triton_kernels.py` (1,078 lines) are extracted verbatim from the top of that record log (recorded
  before PR #315's DC attention rebase in `7850239`). `orig_run.sh`: `torchrun --standalone --nproc_per_node=8 train_gpt.py`.
- Original run: 1,375 steps (1,365 scheduled + 10 extension), 1.243 min record (78.427 s on 8xH100 in `prefix-1375-8x`,
  595.694 s on 1xH100 in `1b20ccf2` at val CE 3.2767).
- Recipe: 11 layers (layer 6 skips attention), 6 heads of 128, width 768, paired-head attention on layers `(0, 2, 5, 9)`,
  learnable XSA on non-paired layers `(1, 3, 4, 7, 8, 10)`, MUDD dynamic dense skip connections at layer 10 and post-loop,
  hashed bigram embedding (`50304 * 15` rows, dim 192) with sign trick and sparse all-to-all gradient comms, 5 value
  embeddings, FP8 MLP up-projection forward, FP8 `lm_head` fused into `FusedSoftcappedCrossEntropy` with multi-token
  prediction and the new **prefix-token prediction** auxiliary loss (`0.25 -> 0.25` in stage 0, `0.25 -> 0.0` in stage 1,
  `0.0` in stage 2 and extension), NorMuon + Adam (`cooldown_frac = 0.60`, untied at step 911).
- Expected step count here: 1,375 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_swe_pretrain_shards` cuts `<data>/train/tokens.bin` (`uint32` Marin IDs `< 128256`, read via parallel `preadv` into
     pinned `int32` buffers) into 21 virtual shards of ~100M tokens aligned to whole sessions via `offsets.npy`.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the record's unseeded default; `--seed s > 0`
     seeds CPU and CUDA RNGs before model init).
   - Validation stays every 250 steps and after step 1,375 on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the
     training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, `value_embeds` (`5 * 128256 * 768`), and `prefix_table`.
   - `triton_kernels.CE_KERNEL_VOCAB_SIZE = 128256`.
   - Prefix-token-prediction lookup table (`build_prefix_table`): derived from the Marin byte vocabulary in
     `<data>/tokenizer/tokenizer.json` (the 128,000 byte-BPE tokens, leaving out the 256 added special tokens just as
     `tiktoken` leaves out `<|endoftext|>`), mapping each token to its longest proper byte-prefix token via the sorted
     ancestor stack (127,744 valid prefixes, verified identical to exhaustive prefix probing). Removes the offline-unsafe
     `tiktoken` GPT-2 download.
   - `Hyperparameters.bigram_vocab_size` resized proportionally from `50304 * 15` (`754,560`) to `128256 * 15`
     (`1,923,840`, 240,480 rows/rank across 8 GPUs, dim 192).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in
     the training section (1,375 clocked steps). Compile/warmup (whose weight and optimizer updates are reset to
     `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` at `last_step` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0,
     writing `model.pt`, `config.json` (architecture, YaRN frequencies and scales, dtypes, step count, clocked seconds,
     val loss), and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`), including paired-head RoPE and
     interleaving, partial key offset on layers `(3, 10)`, XSA (`F.normalize(..., eps=1e-4)`), MUDD layer-10 and post-loop
     dynamic dense skip connections, bigram sign-trick embedding (`bigram_hash` matching `get_bigram_hash` with `(mod, x[1])`
     at position 1), bf16 `relu(x @ W1^T)^2 @ W2`, and 2048-row logit slabbing via `swe_pretrain_common.chunked_logits`.
     `context = 32768`, `bos_id = 128000`.
6. Compatibility (`triton_kernels.py`, `train.py`), no change of the algorithm.
   - At `VOCAB_SIZE = 128256`, the fused CE kernel's bf16 shared-memory sigmoid cache would need `256,512` bytes (250.5 KB),
     exceeding H100's 227 KB per-block limit. When `VOCAB_SIZE * 2 > 227 * 1024`, the kernel sets `shared_mem = 0` and
     recomputes the cached `__nv_bfloat16` sigmoid value from the logit row with the identical expression.
   - 64-bit `(int64_t)` row pointer offsets in `ce_fwd_bwd_kernel` (`65536 * 128256 > 2^32`).
   - Dropped unused 16.8 GB `logits` from `FusedSoftcappedCrossEntropy` `ctx.save_for_backward` (`grad_input` is already
     computed in `forward`).
   - `CUDA_HOME` include path fallback (`/usr/local/cuda-12.8/include`) for `torch.cuda._compile_kernel`.
   - Eval `lm_head + softcap + F.cross_entropy` runs in 8,192-row slabs so `[262144, 128256]` fp32 logits (134.5 GB/GPU)
     are never materialized at once.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` uses `itertools.cycle(files)` so multi-epoch runs and the 14-step warmup on `dev` wrap
     cleanly (1,375 training steps consume 480.8M of 2.07B train tokens, ~0.23 epochs).
8. 32K context lock (`docs/PORTING_32K.md`).
   - Every stage's `train_max_seq_len = 32768` (was `896 -> 2048 -> 2048 -> 2048`).
   - Every attention window (`ws_short`, `ws_long`, `ws_post_yarn_ext`) is fixed at `256 * 128 = 32768` tokens from step 0
     (doubled to `65536` interleaved positions on paired-head layers `(0, 2, 5, 9)`). Partial key offset stays on layers
     `(3, 10)` (`key_offset = [i in (3, 10) ...]`).
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`) and half-truncated dims and applies `self.apply(384, 32768)`
     once so YaRN is fixed at 32K from step 0 with no window warmup transitions.
   - Sessions `> 32,768` tokens are split into consecutive `<= 32,768` chunks (`offsets.npy`, BOS only at session starts)
     and greedily packed per rank via the recipe's `Shard.next_batch` aligner (`swe_pretrain_common.chunk_offsets` on `offsets.npy`, with `pack_chunk_doc_ids` document masks in `model.py`);
     `TRAIN_MAX_NUM_DOCS[65536] = 128`.
   - Tokens per optimizer step (rounded to whole 32,768-token sequences per GPU, `>= 1` per GPU; 8 GPUs):
     - Stage 0 (steps 0..455, 455 steps): `131,072 -> 262,144` (0.5 -> 1 seq/GPU, **2.00x**, +131,072).
     - Stage 1 (steps 455..910, 455 steps): `262,144 -> 262,144` (1.0 -> 1 seq/GPU, **1.00x**, unchanged).
     - Stage 2 (steps 910..1365, 455 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Stage 3 ext (steps 1365..1375, 10 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Total across 1,375 steps: `361,758,720 -> 480,772,096` tokens (**1.329x**, +32.9%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each step keeps the detached per-token mean training loss (`_nt_loss_vec.detach().mean() * grad_scale`, nats/token)
     on the GPU alongside `(clock.steps(), clock.total())` recorded right after `clock.stop()`, with zero device-to-host
     sync or collective inside the clocked loop. After the clocked steps end (`last_step`), losses are averaged across
     all 8 ranks (`dist.all_reduce(..., AVG)`) and rank 0 writes all 1,375 rows to `<out>/train_curve.jsonl` via
     `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
