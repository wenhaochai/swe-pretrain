# Slowrun tiny #4: per-head attention gate (val loss 3.385, 14.6 min), SWE-PreTrain port (32K context lock)

- Record: Add gating per attention head
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #04 (val loss 3.385, 14.6 mins)
- Date: 2026-03-04 (`03/04/26`)
- Contributors: @ChinmayK0607
- Source: https://github.com/qlabs-eng/slowrun/blob/781d005e8e99a8af0ee9ab356a4c543778730f6b/tiny/train.py (commit `781d005e8e`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `781d005e8e99a8af0ee9ab356a4c543778730f6b` ("Implement per-head
  attention gate and optimizer changes (#23)", 2026-03-04), by `@ChinmayK0607`, file `tiny/train.py` (saved verbatim as
  `orig_train.py`). Data prep: `prepare_data.py` at the same commit.
- Recipe over #3: adds a zero-initialized per-head sigmoid attention gate (`attn_gate`: `Linear(12, n_head, bias=False)`
  on `x[..., :12]` multiplying each head's attention output `y`), excluded from Muon and optimized by AdamW at
  `lr = SCALAR_LR`, `betas = (0.9, 0.99)`, `wd = 0.0`. All other architecture and optimizer settings match #3 (16 layers,
  8 heads, 1024 wide, U-Net skips, SwiGLU MLP, alternating `ve_projs`, softcap 15, dropout 0.1,
  `total_batch_size=524,288`, 16 epochs over 100M tokens, ZeRO-2 `DistMuonAdamW`, `wd=0.8`, `warmdown_ratio=0.5`,
  seed 42, 15-minute Tiny Track cap).

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`). Builds `prepare_data.py`'s sequences in memory from `tokens.bin` +
   `offsets.npy`: `train` concatenates whole sessions in `np.random.default_rng(0).permutation(N)` order up to
   100,000,000 tokens (`NC.slowrun_subset`: 2,297 sessions, 99,967,098 tokens); `dev` takes the first 10,000,000 tokens
   of `dev/tokens.bin`. Consecutive `(T+1)`-token sequences are shuffled with `RandomState(43)` (train) /
   `RandomState(42)` (dev), matching `prepare_data.py`. Adds `--data`, `--out`, `--seed` (`42 + args.seed`).
2. Vocab 128256 (`NC.VOCAB`) in place of GPT-2's 50257. `token_bytes` for validation BPB comes from `_marin_token_bytes`
   (BOS 128000 and EOS 128001 count 0 bytes). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around each
   optimizer step; stops when the 900 s Tiny Track budget is spent.
4. Saving: rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` after training.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) copying the
   record's gated-attention + U-Net + SwiGLU `GPT` classes and using the recipe's SDPA path on CPU and GPU, with bf16
   `wte`, bf16 autocast on CUDA, and `NC.chunked_logits` for the `lm_head` + softcap projection to avoid 16.8 GB temporaries at 32K.
6. Compatibility fixes: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface`
   (`kernels 0.19` offline compatibility on `torch 2.10.0+cu128`).
7. Wrap-around: none needed (`DataLoader` already runs multi-epoch with per-epoch batch shuffling).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`) and `GPTConfig.sequence_len = 32768`.
   - `--device-batch-size` default `1` (was `16`), keeping per-GPU micro-batch tokens at `32,768`, `grad_accum_steps = 2`,
     and tokens per optimizer step at `524,288` (0% change; `num_iterations = 3048` across 16 epochs).
   - `_compute_window_sizes` sets both `long_w` and `short_w` to `config.sequence_len` (`32,768`): full causal attention
     across all 32,768 positions. RoPE base `10000` and `head_dim = 128` are unchanged.
   - Data: sessions longer than 32,768 tokens span consecutive 32,769-token chunks with no interior tokens dropped.
   - Scoring: `model.py` sets `context = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): rank 0 records `(step, clock.total(), train_loss)` on GPU tensors at every clocked
   step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), Muon momentum warmup (`get_muon_momentum`),
    and 16-epoch boundaries (`get_progress_epoch`, per-epoch batch reshuffle `DataLoader.advance_to_epoch`, and
    epoch-boundary validation) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))`
    (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial and per-epoch-boundary evaluation on 10M `dev/tokens.bin` tokens outside the clock.
GPT-2-tied parts: `tiktoken` and EOT byte-count rule (replaced as in item 2).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
