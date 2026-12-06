# Speedrun #91: 2026-08-06-CanonicalMasking, SWE-PreTrain 32K port

- Record: Mask logits for infeasible token continuations during validation. (`2026-08-06-CanonicalMasking`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #91 (1.126 minutes)
- Date: 2026-08-06 (`08/06/26`)
- Contributors: @jvarho
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/a3e9f12 (commit `a3e9f12`, `records/track_1_short/2026-08-06-CanonicalMasking`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `a3e9f12` ("Track 1: Canonical token masking (-0.8s?, -15
  steps) (#350)"), PR #350, by @jvarho (co-authored on merge by ClassicLarry).
- Record dir: `records/track_1_short/2026-08-06-CanonicalMasking` (holds the 1xH100 ablation logs `baseline-1270`,
  `baseline-1285`, `pr-344-1300`, `pr-344-1315`; commit `a3e9f12` adds timed background mask construction on top of
  `c476943`'s 1,250 scheduled steps and drops extension iterations `45 -> 40` for the 1.126 min README record). Files at
  `a3e9f12`, saved verbatim as `orig_*`: `train_gpt.py` (2,780 lines), `triton_kernels.py` (2,542 lines),
  `dc_triton_kernels.py` (1,339 lines), `run.sh`.
- Original run: 1,290 steps (1,250 scheduled + 40 extension), 1.126 min record (~67.6 s on 8xH100; 1xH100 ablation in
  `pr-344-1300/` gave mean val CE 3.27750 masked / 3.27920 unmasked).
- Recipe: Identical model, optimizer, and FP8/Triton stack to record #90 (`qk_dim = 96`, `head_dim = 128`, packed FP8 QKV
  fwd+bwd, full FP8 ReLU^2 MLP fwd+bwd, MUDD dynamic gates, layer-10 post-only DC attention `window = 112`, hashed bigram
  embedding `50304 * 15 // 2` × 768 with sign trick and sparse comms, prefix-token prediction + MTP, NorMuon + Adam with
  `cooldown_frac = 0.60`, untied at step 833), shortened to 1,250 scheduled + 40 extension = 1,290 steps by masking
  infeasible BPE continuations (`build_canonical_mask`) during validation only, plus fp32 upcast before the eval softcap.
- Expected step count here: 1,290 steps (unchanged; speedrun rules have no wall-clock cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`train.py`).
   - `_swe_pretrain_shards` cuts `<data>/train/tokens.bin` (`uint32` Marin IDs `< 128256`, read via parallel `preadv` into
     pinned `int32` buffers) into 21 virtual shards of ~100M tokens aligned to whole sessions via `offsets.npy`.
   - `BOS_ID = 128000` (Marin `<|begin_of_text|>`) in place of GPT-2's `50256`.
   - CLI `--data`, `--out`, `--seed` parsed via `argparse` (`--seed 0` keeps the unseeded default; `--seed s > 0` acts as
     `TRAIN_SEED=s` and seeds CPU and CUDA RNGs).
   - Validation stays every 250 steps and after step 1,290 on `<data>/dev/tokens.bin` (10,485,760 tokens, outside the
     training clock; trains nothing).
2. Vocab size `128256` in place of `50257` / `50304` (already a multiple of 128).
   - `GPT(vocab_size=128256)` sizes `lm_head`, `embed`, `value_embeds` (`5 * 128256 * 768`), and `prefix_table`.
   - `triton_kernels.CE_KERNEL_VOCAB_SIZE = 128256`.
   - Prefix-token-prediction lookup table (`build_prefix_table`): JSON parsing of `<data>/tokenizer/tokenizer.json` runs at
     import (untimed); the O(V log V) sorted ancestor stack construction runs inside step 0's clocked interval on the
     128,000 byte-BPE Marin tokens (leaving out the 256 added special tokens).
   - `Hyperparameters.bigram_vocab_size` resized proportionally from `50304 * 15 // 2` (`377,280`) to `128256 * 15 // 2`
     (`961,920`, 120,240 rows/rank across 8 GPUs, dim 768).
   - **Canonical continuation logit mask (`build_canonical_mask`, `BackgroundCanonicalMask`, `canon_mask`)**: **dropped**.
     In the original recipe it is used exclusively inside `if not self.training:` for GPT-2 validation loss (it never
     affects training gradients or weights, and its rules are specific to GPT-2 pretokenization and contractions). Because it affects only GPT-2 validation and not training weights, it is dropped; validation computes unmasked CE (preserving #91's fp32 upcast before the eval
     softcap).
3. SWE-PreTrain clock (`train.py`).
   - `clock.init(--out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step in
     the training section (1,290 clocked steps; step 0's interval includes `build_prefix_table`). Compile/warmup (reset to
     `initial_state`) and validation stay outside the clock.
4. Saving (`train.py`).
   - Replaces `torch.save(logs/<run>/state_step*.pt)` at `last_step` with `swe_pretrain_common.save_ckpt(--out, ...)` on rank 0,
     writing `model.pt` (excluding training-only FP8 scale/amax buffers), `config.json`, and `tokenizer.json`.
5. `model.py` (scoring interface).
   - Plain-PyTorch transcription of `GPT.forward` in eval mode (`self.training == False`, unmasked), including 96-dim QK
     norm + RoPE + paired-head interleave + key offset on `(3, 10)`, layer-10 post-only DC attention correction
     (`window = 112`), algebraic XSA on `(1, 3, 4, 7)`, MUDD dynamic gates and residual skips, bigram sign-trick embedding
     (`bigram_hash` matching `get_bigram_hash` with `(mod, x[1])` at position 1), transposed O projection, bf16
     `relu(x @ W1^T)^2 @ W2`, fp32 softcap `23 * sigmoid((logits.float() + 5) / 7.5)`, and 2048-row logit slabbing via
     `swe_pretrain_common.chunked_logits`. `context = 32768`, `bos_id = 128000`.
6. Compatibility (`triton_kernels.py`, `train.py`), no change of the algorithm.
   - At `VOCAB_SIZE = 128256`, the fused CE kernel's bf16 shared-memory sigmoid cache (`256,512` B) exceeds H100's 227 KB
     per-block limit; past that limit `shared_mem = 0` and the kernel recomputes the cached `__nv_bfloat16` sigmoid value
     from the logit row with the identical expression.
   - 64-bit `(int64_t)` row pointer offsets in `ce_fwd_bwd_kernel` (`65536 * 128256 > 2^32`), dropped unused 16.8 GB `logits`
     from `FusedSoftcappedCrossEntropy` `ctx.save_for_backward`, and `CUDA_HOME` (`/usr/local/cuda-12.8/include`) include path.
   - `max_quant_tiles` in `GPT.init_mlp` sized for `max(24 * 2048, 2 * 32768) = 65536` tokens/rank in stage 2.
   - Eval `lm_head + softcap + F.cross_entropy` runs in 8,192-row slabs so `[262144, 128256]` fp32 logits (134.5 GB/GPU)
     are never materialized at once.
   - `dc_triton_kernels.py` is unchanged from `orig_dc_triton_kernels.py`.
7. Wrap-around (`train.py`).
   - `distributed_data_generator` uses `itertools.cycle(files)` so multi-epoch runs and the 14-step warmup on `dev` wrap
     cleanly (1,290 training steps consume 455.6M of 2.07B train tokens, ~0.22 epochs).
8. 32K context lock (`docs/PORTING_32K.md`).
   - Every stage's `train_max_seq_len = 32768` (was `896 -> 2048 -> 2048 -> 2048`).
   - Every attention window (`ws_short`, `ws_long`, `ws_post_yarn_ext`) is fixed at `256 * 128 = 32768` tokens from step 0
     (doubled to `65536` interleaved positions on paired-head layers `(0, 2, 5, 9)`). Layer 10's local DC cross-head
     correction keeps its kernel-fixed 112-token composition neighborhood (`assert window <= 128`) on top of the 32K base
     attention. Partial key offset stays on `(3, 10)`.
   - `Yarn.reset()` keeps the recipe's RoPE base (`1024`), `qk_dim = 96` (`rotary_dim = 48`), and `0.1 * sqrt(128/96)` base
     scale and applies `self.apply(384, 32768)` once so YaRN is fixed at 32K from step 0.
   - Sessions `> 32,768` tokens are split into consecutive `<= 32,768` chunks (`offsets.npy`, BOS only at session starts)
     and greedily packed per rank via the recipe's `Shard.next_batch` aligner (`swe_pretrain_common.chunk_offsets` on `offsets.npy`, with `pack_chunk_doc_ids` document masks in `model.py`);
     `TRAIN_MAX_NUM_DOCS[65536] = 128`.
   - Tokens per optimizer step (rounded to whole 32,768-token sequences per GPU, `>= 1` per GPU; 8 GPUs):
     - Stage 0 (steps 0..417, 417 steps): `131,072 -> 262,144` (0.5 -> 1 seq/GPU, **2.00x**, +131,072).
     - Stage 1 (steps 417..833, 416 steps): `262,144 -> 262,144` (1.0 -> 1 seq/GPU, **1.00x**, unchanged).
     - Stage 2 (steps 833..1250, 417 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Stage 3 ext (steps 1250..1290, 40 steps): `393,216 -> 524,288` (1.5 -> 2 seq/GPU, **1.33x**, +131,072).
     - Total across 1,290 steps: `343,146,496 -> 455,606,272` tokens (**1.328x**, +32.8%).
   - Scoring `model.py` sets `CONTEXT = 32768`.
9. Training-loss log (`docs/PORTING_32K.md`).
   - Each step keeps the detached per-token mean training loss (`_nt_loss_vec.detach().mean() * grad_scale`, nats/token)
     on the GPU alongside `(clock.steps(), clock.total())` recorded right after `clock.stop()`, with zero device-to-host
     sync or collective inside the clocked loop. After the clocked steps end (`last_step`), losses are averaged across
     all 8 ranks (`dist.all_reduce(..., AVG)`) and rank 0 writes all 1,290 rows to `<out>/train_curve.jsonl` via
     `swe_pretrain_common.log_train_point`.

Optional upstream `--run_evals` (`evals.hellaswag`) remains `False` by default and is not bundled in this port.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
