# Slowrun Limited Compute Track #1: Baseline: 2.7B transformer, Muon, dropout 0.1, weight decay 1.6 (val loss 3.402, ~47 mins), SWE-PreTrain port (32K context lock)

- Record: Baseline: 2.7B transformer, Muon, dropout 0.1, weight decay 1.6
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #01 (val loss 3.402, ~47 mins)
- Date: 2026-02-26 (`02/26/26`)
- Contributors: @akshayvegesna
- Source: https://github.com/qlabs-eng/slowrun/blob/0d49316316dc6684049a679e03958c3fb612a8fd/train.py (commit `0d49316316`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Record: NanoGPT Slowrun, Limited Compute Track (1 hour), row #1 — "Baseline: 2.7B transformer, Muon, dropout 0.1, weight decay 1.6" (2026-02-26), by akshayvegesna.
- Source: https://github.com/qlabs-eng/slowrun, commit `0d49316316dc6684049a679e03958c3fb612a8fd`, file `train.py` (saved verbatim as `orig_train.py`), with data-preparation reference `prepare_data.py` at the same commit.
- Recipe summary: 30-layer, 14-head, 1792-dim Transformer (`head_dim = 128`), RoPE (base 10000), QK RMSNorm, per-token value-embedding tables (`value_embeds` on alternating layers, gated by `2 * sigmoid(ve_gate)`), per-layer `resid_lambdas` / `x0_lambdas`, ReLU^2 MLP (`4 * n_embd` with residual dropout), residual dropout 0.1, logit tanh softcap 15; ZeRO-2 `DistMuonAdamW` (`matrix_lr = 0.08 * 0.25 = 0.02`, `scalar_lr = 0.5 * 0.25 = 0.125`, `embedding_lr = 0.3 * 0.25 = 0.075`, `unembedding_lr = 0.004 * 0.25 = 0.001`, `weight_decay = 1.6`, `warmdown_ratio = 0.5`); `total_batch_size = 524,288` tokens, 12 epochs over 100M tokens (deterministic batch order repeated each epoch without per-epoch reshuffling), seed 42, 1-hour Limited Compute Track cap.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`). Reads SWE-PreTrain's standard split directories (`<data>/train` and `<data>/dev`) directly from `tokens.bin` + `offsets.npy` with no extra dataset files: `train` concatenates whole sessions in `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`NC.slowrun_subset`: 2,297 sessions, 99,967,098 tokens; each session starts with BOS 128000 and ends with EOS 128001), and `dev` takes the first 10,000,000 tokens of `dev/tokens.bin`. Streams are cut into consecutive `(T+1)`-token sequences (remainder dropped) and shuffled with `RandomState(43)` for `train` and `RandomState(42)` for `dev`, matching `prepare_data.py`. Adds `--data`, `--out`, and `--seed` (`42 + args.seed`, so `--seed 0` keeps seed 42).
2. Vocabulary (`NC.VOCAB = 128256`). Replaces GPT-2 (`50257`, `tiktoken`) with the Marin / Llama 3 vocabulary (`128256`; `pad_vocab_size_to=64` leaves `128256` unchanged, and `128256 % 8 == 0` for `DistMuonAdamW` ZeRO-2 sharding). `_marin_token_bytes` computes per-token UTF-8 byte lengths from `tokenizer.json` for in-training validation BPB logging (BOS 128000 and EOS 128001 count 0 bytes, matching GPT-2 EOT).
3. SWE-PreTrain clock (`swe_pretrain.clock`). Calls `clock.init(args.out)` after `dist.init_process_group` and wraps each optimizer step in `clock.start()` / `clock.stop()`, stopping training when the 3,600 s (1-hour) Limited Compute Track budget is spent.
4. Checkpoint saving (`NC.save_ckpt`). After training, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}`.
5. Scoring interface (`model.py`). Exposes `load(ckpt_dir, device) -> NC.Model` with `context = 32768`, copying the record's model architecture, running the SDPA causal attention path on CPU and GPU (under bf16 autocast on CUDA), loading `model.pt` with `mmap=True` so multi-GPU scoring workers share host pages, and computing `lm_head` + softcap in row chunks via `NC.chunked_logits`.
6. Compatibility fixes (no algorithmic change):
   - Flash Attention 3: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` in place of unversioned `'varunneal/flash-attention-3'` (`kernels >= 0.19` requires an explicit version; requires the `kernels-community/flash-attn3` v1 build in the local HF `kernels` cache when running offline on Hopper GPUs).
   - 80 GB H100 memory fit at 30 layers x 32,768 tokens x 128,256 vocab: `GPT.forward` applies `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (preserving per-block dropout RNG states) across each transformer block and across 4,096-token `lm_head` + softcap cross-entropy chunks during training, and evaluates cross-entropy in 4,096-token chunks during validation. Forward losses and backward gradients are mathematically identical to uncheckpointed execution.
7. Data loader wrap-around: none needed (`DataLoader` already loops multi-epoch deterministically without per-epoch reshuffling, matching commit `0d49316`).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`) and `GPTConfig.sequence_len = 32768`.
   - `--device-batch-size` default set to `1` (was `4`), changing the per-GPU micro-batch from `4 x 2,048 = 8,192` tokens (`grad_accum_steps = 8`) to `1 x 32,768 = 32,768` tokens (`grad_accum_steps = 2`) across 8 GPUs. Total tokens per optimizer step stay at `524,288` (`0%` change; `num_iterations = 2,286` across 12 epochs).
   - `_compute_window_sizes` sets both `long_w` and `short_w` to `config.sequence_len` (`32,768`, replacing `sequence_len // 2` on `S` layers) so every layer uses full 32,768-token causal attention from step 0. RoPE base `10000` and `head_dim = 128` are unchanged.
   - Sessions longer than 32,768 tokens span consecutive 32,769-token chunks in the concatenated session stream with no interior tokens dropped (`BOS 128000` stays only at session starts).
   - `model.py` sets `context = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): rank 0 appends `(step, clock.total(), train_loss)` (keeping `train_loss` on GPU during the timed loop) at every clocked optimizer step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (epoch boundary tracking) maps each of the recipe's `12` epochs onto `p in [e/12, (e+1)/12)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (early stopping is disabled at default `-1`, so unclocked `dev` passes train nothing; passing `--patience >= 0` or `--save-result` enables them).
GPT-2-tied parts: `tiktoken` and EOT byte-count rule (replaced as in item 2).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
