# Slowrun tiny #1: baseline (300M transformer, weight decay 0.8, dropout 0.1; val loss 3.428, 13.7 min), SWE-PreTrain port (32K context lock)

- Record: Baseline: 300M transformer, weight decay 0.8, dropout 0.1
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #01 (val loss 3.428, 13.7 mins)
- Date: 2026-03-02 (`03/02/26`)
- Contributors: @akshayvegesna
- Source: https://github.com/qlabs-eng/slowrun/blob/22c1618d843a692384b0329f309ddfb4b5df9ff6/tiny/train.py (commit `22c1618d84`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `22c1618d843a692384b0329f309ddfb4b5df9ff6` ("Add tiny track",
  2026-03-02), by `@akshayvegesna`, file `tiny/train.py` (saved verbatim as `orig_train.py`).
- Data prep: `prepare_data.py` at the same commit
  (GPT-2 tiktoken; each document led by `<|endoftext|>`; stream cut to 100M train / 10M val tokens, split into
  consecutive `(T+1)`-token sequences with remainder dropped, shuffled with `np.random.seed(43)` for train and `42` for val).
- Recipe: 16 layers, 8 heads, 1024 wide (`head_dim=128`), RoPE (base 10000), QK RMSNorm, value-embedding projections
  from `x0` on alternating layers (`ve_projs` + sigmoid `ve_gate`), ReLU^2 MLP (`4 * n_embd`), logit tanh softcap 15,
  dropout 0.1; originally `seq_len=2048` with SSSL sliding windows (1024 / 2048); `total_batch_size=524,288` tokens
  (`device_batch_size=16`, `grad_accum_steps=2` across 8 GPUs); 16 epochs over 100M tokens (~3048 steps), batch order
  reshuffled each epoch with `torch.Generator` seed = epoch; ZeRO-2 `DistMuonAdamW` (Polar Express Muon `lr=0.04` +
  AdamW `embedding_lr=0.15`, `unembedding_lr=0.001`, `scalar_lr=0.25`, `wd=0.8`, `warmdown_ratio=0.5`); bf16 autocast,
  `torch.compile(dynamic=False)`, FA3 with SDPA fallback; seed 42; 15-minute Tiny Track cap.

## Port changes (full diff in `PORT.diff`)

1. Data loader (`_swe_pretrain_sequences`, `DataLoader`). Accepts a SWE-PreTrain split dir and builds `prepare_data.py`'s sequences
   in memory from `tokens.bin` + `offsets.npy`: `train` concatenates whole sessions in
   `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`NC.slowrun_subset`: 2,297 sessions,
   99,967,098 tokens; each session starts with BOS 128000 and ends with EOS 128001); `dev` takes the first 10,000,000
   tokens of `dev/tokens.bin`. Streams are split into consecutive `(T+1)`-token sequences (remainder dropped) and
   shuffled with `RandomState(43)` (train) / `RandomState(42)` (dev), matching `prepare_data.py`. Adds `--data`,
   `--out`, `--seed` (`42 + args.seed`, so `--seed 0` keeps seed 42).
2. Vocab 128256 (`NC.VOCAB`) in place of GPT-2's 50257 (`pad_vocab_size_to=64` leaves 128256 unchanged, and
   `128256 % 8 == 0` for `DistMuonAdamW` ZeRO-2 sharding). `token_bytes` (used only for validation BPB logging) is
   computed from `tokenizer.json` via `_marin_token_bytes` (BOS 128000 and EOS 128001 count 0 bytes, matching EOT).
   `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`, `clock.start()` / `clock.stop()` around each
   optimizer step; breaks out of the training loop when the 900 s budget (= Tiny Track 15-minute cap) is spent.
4. Saving: after training, rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt`.
5. `model.py`: standalone scoring interface (`load(ckpt_dir, device) -> NC.Model`, `context = 32768`) copying the
   record's model classes and using the recipe's own SDPA path on CPU and GPU, with bf16 `wte`, bf16 autocast on CUDA,
   and `NC.chunked_logits` for the `lm_head` + softcap projection to avoid 16.8 GB temporaries at 32K.
6. Compatibility fixes: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface`
   in place of unversioned `'varunneal/flash-attention-3'` (`kernels 0.19` requires an explicit version and trusted org
   on offline compute nodes; this build is cached for `torch 2.10.0+cu128`).
7. Wrap-around: none needed (`DataLoader` already runs multi-epoch with per-epoch batch shuffling).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was `2048`) and `GPTConfig.sequence_len = 32768`.
   - `--device-batch-size` default `1` (was `16`), keeping per-GPU micro-batch tokens at `1 x 32,768 = 32,768`
     (`16 x 2,048`), `grad_accum_steps = 2`, and tokens per optimizer step at `16 x 32,768 = 524,288` (0% change;
     `num_iterations = 3048` across 16 epochs, 381 micro-steps per epoch).
   - `_compute_window_sizes` sets both `long_w` and `short_w` to `config.sequence_len` (`32,768`, replacing
     `sequence_len // 2` on `S` layers): full causal attention across all 32,768 positions. RoPE base `10000` and
     `head_dim = 128` are unchanged.
   - Data: sessions longer than 32,768 tokens span consecutive 32,769-token chunks in the concatenated session stream
     with no interior tokens dropped (`BOS 128000` stays only at session starts).
   - Scoring: `model.py` sets `context = 32768`.
9. training-loss log (`docs/PORTING_32K.md`): rank 0 records `(step, clock.total(), train_loss)` on GPU tensors at every clocked
   step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after the clocked loop ends.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), Muon momentum warmup (`get_muon_momentum`),
    and 16-epoch boundaries (`get_progress_epoch`, per-epoch batch reshuffle `DataLoader.advance_to_epoch`, and
    epoch-boundary validation) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))`
    (with rank 0's `clock.total()` broadcast across DDP ranks after each step); data order per step within each epoch is
    unchanged, and the clock stops training at the 900 s cap.

Validation stays: initial and per-epoch-boundary evaluation on 10M `dev/tokens.bin` tokens (38 steps of 262,144 tokens),
outside the clock (`patience = -1`).
GPT-2-tied parts: `tiktoken` and EOT byte-count rule (replaced as in item 2).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
