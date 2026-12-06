# Slowrun Limited Compute Track (1 hour) #8: Run layers 15-20 3 times before layers 21-29 for the last 3 epochs

- Record: Run layers 15-20 3 times before layers 21-29 for the last 3 epochs
- Track and number: NanoGPT Slowrun Limited Compute Track (1 hour), #08 (val loss 3.278, 55.7 mins)
- Date: 2026-03-11 (`03/11/26`)
- Contributors: @akshayvegesna
- Source: https://github.com/qlabs-eng/slowrun/blob/64be4733075251c7da1d8b25529963520b16cdb8/train.py (commit `64be473307`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Record: NanoGPT Slowrun Limited Compute Track (1 hour) #8 — Run layers 15-20 3 times before layers 21-29 for the last 3 epochs (val loss 3.278, 55.7 mins, 2026-03-11)
- Contributors: `akshayvegesna` (https://x.com/akshayvegesna)
- Source: https://github.com/qlabs-eng/slowrun/blob/64be4733075251c7da1d8b25529963520b16cdb8/train.py (commit `64be4733075251c7da1d8b25529963520b16cdb8`, saved verbatim as `orig_train.py`; data preparation reference `prepare_data.py` at the same commit)
- Recipe summary: Record #7 extended to run decoder layers 15-20 three times in total (one initial pass plus two replays, each receiving its matching U-Net encoder skip connections) before layers 21-29 starting at epoch 10 (`warmdown_ratio = 0.4`, `12` epochs, `524,288` tokens/step).

Note on compilation: each `Block` (and `mtp_block` where present) is compiled via `Block.compile(dynamic=False)` while keeping outer `GPT.forward` eager so non-reentrant activation checkpointing frees custom FA3 and MLP activations after every layer.

## Changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`): reads `<data>/{train,dev}/{tokens.bin,offsets.npy}` directly without creating intermediate dataset files. `train` concatenates whole sessions in `np.random.default_rng(0).permutation(N)` order up to `100,000,000` tokens (`NC.slowrun_subset`); `dev` takes the first `10,000,000` tokens of `dev/tokens.bin`. Consecutive `(T + 1)`-token sequences are shuffled with `RandomState(43)` (train) and `RandomState(42)` (dev), matching `prepare_data.py`. Adds `--data`, `--out`, and `--seed` (`42 + args.seed`, so `--seed 0` preserves seed `42`).
2. Vocabulary (`128,256` Marin / Llama 3 tokenizer in place of GPT-2's `50,257`): removes `tiktoken` and computes per-token UTF-8 byte lengths for in-training validation BPB from `<data>/tokenizer/tokenizer.json` (`_marin_token_bytes`), counting `0` bytes for `BOS` (`128000`) and `EOS` (`128001`) just as `prepare_data.py` / `train.py` counted `0` bytes for GPT-2 `<|endoftext|>`.
3. SWE-PreTrain clock (`swe_pretrain.clock`): calls `clock.init(args.out)` after `dist.init_process_group`, wraps each optimizer step in `clock.start()` / `clock.stop()`, and exits the training loop when the 3,600 s (1-hour) Limited Compute Track budget is spent.
4. Checkpoint saving (`NC.save_ckpt`): rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` at the end of training, including `dupe_layers` (`[15, 21]` once layer duplication has been enabled, else `None`).
5. Scoring interface (`model.py`): standalone `load(ckpt_dir, device) -> NC.Model` (`context = 32768`) copying the record's `GPT` architecture and restoring `set_dupe_layers(*meta['dupe_layers'])` when active, using PyTorch SDPA causal attention on CPU and CUDA, bf16 `wte` and bf16 autocast on CUDA, and `NC.chunked_logits` (`out[0][None]` for batch 1) so 32K × 128,256 scoring never materializes extra 16.8 GB fp32 temporaries.
6. Compatibility fixes (`torch 2.10.0+cu128`, Hopper H100 80 GB, offline runtime):
   - `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` from the local Hugging Face kernels cache (required at training time on Hopper GPUs with `HF_HUB_OFFLINE=1`).
   - Sets `torch._dynamo.config.cache_size_limit = 64` and defaults `WANDB_MODE` to `offline`.
   - At `32,768` sequence length (`4x` more tokens per GPU micro-step than `4 x 2,048`) and `128,256` vocabulary (`2.55x` wider head), uncheckpointed activations + fp32 logits of this 30-layer (42-pass with 3x layers 15-20) `1792`-dim model exceed 80 GB HBM: `GPT.forward` computes `lm_head` + softcap + `F.cross_entropy` in `2,048`-token chunks and wraps `Block` calls in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` during training (preserving RNG state for `Dropout`), which leaves forward losses and gradients unchanged.
7. Data loader wrap-around: none needed (`DataLoader` already iterates across epochs and reshuffles batch order at each epoch boundary).
8. 32K context lock:
   - `MAX_SEQ_LEN = 32768` (was `2048`) and `GPTConfig.sequence_len = 32768`.
   - `--device-batch-size` defaults to `1` (was `4`), giving `262,144` tokens per forward/backward across 8 GPUs, `grad_accum_steps = 2` (was `8`), and `524,288` tokens per optimizer step (`0%` change in tokens per step).
   - `_compute_window_sizes` sets both `long_w` and `short_w` to `32,768` (full causal attention on all layers from step 0; RoPE base `10000` and `head_dim = 128` unchanged).
   - Sessions longer than `32,768` tokens span consecutive `32,769`-token sequences in the concatenated session stream with zero dropped interior tokens.
   - `model.py` sets `context = 32768`.
9. Training-loss log: rank 0 appends `(step, clock.total(), train_loss)` (detached GPU scalar tensor, nats/token) after every clocked optimizer step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop finishes.
10. time-aware schedule (`docs/PORTING_32K.md`): step-indexed schedules (LR warmdown, Muon momentum warmup) use effective progress `p = max(step / num_iterations, clock.total() / budget)` (`budget = SWE_PRETRAIN_TRAIN_SECONDS`, 3,600 s on this track, synchronized from rank 0 across DDP) in place of `step / num_iterations`, and epoch-indexed logic (`dupe_layers` activation (`dupe_start_epoch`), per-epoch reshuffling) maps each of the recipe's `12` epochs onto `p in [e/12, (e+1)/12)` while keeping per-step data order unchanged and stopping at the clock cap.

Validation during training: skipped by default when `--patience < 0` and `--save-result` is unset (early stopping is disabled at default `-1`, so unclocked `dev` passes train nothing; passing `--patience >= 0` or `--save-result` enables them).
GPT-2-specific parts: `tiktoken` GPT-2 encoding and `<|endoftext|>` 0-byte rule replaced with Marin `128,256` vocabulary and `BOS`/`EOS` 0-byte rule (item 2).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
