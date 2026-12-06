# Slowrun Limited Compute Track (1 hour) #11: EMA of weights, hyperparameter tuning

- Record: EMA of weights, hyperparameter tuning
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #11 (val loss 3.252, 59.2 mins)
- Date: 2026-03-18 (`03/18/26`)
- Contributors: @ChinmayK0607, @ms337
- Source: https://github.com/qlabs-eng/slowrun/blob/3fb4428f67e77e3bec53d4eafbb2cfd6f999b684/train.py (commit `3fb4428f67`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Record: NanoGPT Slowrun Limited Compute Track (1 hour) #11 — EMA of weights, hyperparameter tuning (val loss 3.252, 59.2 mins, 2026-03-18)
- Contributors: `ChinmayK0607` (https://x.com/ChinmayKak), `ms337` (https://x.com/madhavsinghal_)
- Source: https://github.com/qlabs-eng/slowrun/blob/3fb4428f67e77e3bec53d4eafbb2cfd6f999b684/train.py (commit `3fb4428f67e77e3bec53d4eafbb2cfd6f999b684`, saved verbatim as `orig_train.py`; data preparation reference `prepare_data.py` at the same commit)
- Recipe summary: 30-layer, 14-head, 1792-dim U-Net SwiGLU Transformer with value residual projections (`ve_projs` + `ve_gate`), per-head sigmoid attention gate (`attn_gate`; XSA removed), logit softcap lowered to `10.0` (`--logit-cap 10.0`), `weight_decay` lowered to `1.3`, decoder layers 15-20 replayed 3x total (`--dupe-loops 2`) starting earlier at epoch 7 (`--dupe-start-epoch 7`), and CPU EMA shadow weight tracking (`--ema-decays "0.95"`, `--ema-start-frac 0.90`, updated every 10 steps) blended `0.7 * final + 0.3 * EMA` at the end of training. 12 epochs over 100M tokens at 524,288 tokens/step, seed 42, 1-hour (3,600 s) cap.

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}` directly without creating intermediate dataset files. `train` concatenates whole sessions in `np.random.default_rng(0).permutation(N)` order up to `100,000,000` tokens (`NC.slowrun_subset`); `dev` takes the first `10,000,000` tokens of `dev/tokens.bin`. Consecutive `(T + 1)`-token sequences are shuffled with `RandomState(43)` (train) and `RandomState(42)` (dev), matching `prepare_data.py`. Adds `--data`, `--out`, and `--seed` (`42 + args.seed`, so `--seed 0` preserves seed `42`).
2. Vocabulary (`128,256` Marin / Llama 3 tokenizer in place of GPT-2's `50,257`): removes `tiktoken` and computes per-token UTF-8 byte lengths for in-training validation BPB from `<data>/tokenizer/tokenizer.json` (`_marin_token_bytes`), counting `0` bytes for `BOS` (`128000`) and `EOS` (`128001`) as `train.py` counted `0` bytes for GPT-2 `<|endoftext|>`.
3. SWE-PreTrain clock (`swe_pretrain.clock`): calls `clock.init(args.out)` after `dist.init_process_group`, wraps each optimizer step (including the `EMATracker` CPU update every 10 steps once `step >= ema_start_step`) in `clock.start()` / `clock.stop()`, and exits the training loop when the 3,600 s (1-hour) Limited Compute Track budget is spent.
4. Checkpoint saving (`NC.save_ckpt`): after training, deterministically applies the recipe's `0.7 * final + 0.3 * EMA` blend whenever `ema_trackers` was initialized (without conditioning on `dev` validation loss), and rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` including `dupe_layers`, `dupe_loops`, and `logit_cap`.
5. Scoring interface (`model.py`): standalone `load(ckpt_dir, device) -> NC.Model` (`context = 32768`) copying the record's `GPT` architecture (restoring `dupe_layers`, `dupe_loops`, and `logit_cap = 10.0`), using PyTorch SDPA causal attention on CPU and CUDA, bf16 `wte` and bf16 autocast on CUDA, and `NC.chunked_logits` (`out[0][None]` for batch 1) so 32K x 128,256 scoring never materializes extra 16.8 GiB fp32 temporaries.
6. Compatibility fixes (`torch 2.10.0+cu128`, Hopper H100 80 GB, offline runtime):
   - `_load_fa3()` loads `get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface` from the local Hugging Face kernels cache (required at training time on Hopper GPUs; falls back to PyTorch SDPA elsewhere).
   - Sets `torch._dynamo.config.cache_size_limit = 64` and defaults `WANDB_MODE` to `offline`.
   - At `32,768` sequence length and `128,256` vocabulary, uncheckpointed activations + fp32 logits of this 30-layer (42-pass from epoch 7) `1792`-dim model exceed 80 GB HBM: `GPT.forward` computes `lm_head` + softcap + `F.cross_entropy` in `4,096`-token chunks and wraps all `Block` calls in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` during training, leaving forward losses and gradients unchanged.
7. Data loader wrap-around: none needed (`DataLoader` iterates across epochs and reshuffles batch order at each epoch boundary).
8. 32K lock:
   - `MAX_SEQ_LEN = 32768` (was `2048`) and `GPTConfig.sequence_len = 32768`.
   - `--device-batch-size` defaults to `1` (was `4`), giving `262,144` tokens per forward/backward across 8 GPUs, `grad_accum_steps = 2` (was `8`), and `524,288` tokens per optimizer step (`0%` change in tokens per step).
   - `_compute_window_sizes` sets both `long_w` and `short_w` to `32,768` (full causal attention on all layers from step 0; RoPE base `10000` and `head_dim = 128` unchanged).
   - Sessions longer than `32,768` tokens span consecutive `32,769`-token sequences in the concatenated session stream with zero dropped interior tokens.
   - `model.py` sets `context = 32768`.
9. Training-loss log: rank 0 records `(step, clock.total(), mean_micro_loss)` on GPU after every clocked optimizer step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop finishes.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup, EMA start (`ema_start_frac`)) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling, late-epoch checkpoint saving) maps each of the recipe's `12` epochs onto `p in [e/12, (e+1)/12)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (early stopping is disabled at default `-1`, so unclocked `dev` passes train nothing; passing `--patience >= 0` or `--save-result` enables them).
GPT-2-specific parts: `tiktoken` GPT-2 encoding and `<|endoftext|>` 0-byte rule replaced with Marin `128,256` vocabulary and `BOS`/`EOS` 0-byte rule (item 2).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
