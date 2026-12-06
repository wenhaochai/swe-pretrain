# Slowrun tiny #9: Add Stochastic Weight Averaging (SWA) (val loss 3.345, 14.6 min), SWE-PreTrain port (32K context lock)

- Record: Add Stochastic Weight Averaging (SWA)
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #09 (val loss 3.345, 14.6 mins)
- Date: 2026-04-01 (`04/01/26`)
- Contributors: @shmublu
- Source: https://github.com/qlabs-eng/slowrun/blob/e094217e7a1abffae5b3ee06737b6d1747d76a48/tiny/train.py (commit `e094217e7a`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `e094217e7a1abffae5b3ee06737b6d1747d76a48` ("Add SWA + checkpoint weight averaging for tiny track (3.345 val loss) (#57)", 2026-04-01), by `@shmublu`, file `tiny/train.py` (saved verbatim as `orig_train.py`).
- Data prep: `prepare_data.py` at the same commit (GPT-2 tiktoken; 100M train / 10M val tokens cut into consecutive `(T+1)`-token sequences, shuffled with `RandomState(43)` for train and `RandomState(42)` for val).
- Recipe: 16 layers, 8 heads, 1024 wide, U-Net skip connections (`skip_weights`), value projections (`ve_projs` + `ve_gate`), per-head attention gate (`attn_gate`, 12 channels), half-truncated RoPE (base 10000), partial key offset on long-window layers, SwiGLU MLP, `resid_lambdas` 1.1, `x0_lambdas` 0.1, logit tanh softcap 15, dropout 0.1; batch 524,288 tokens; 16 epochs over 100M tokens (~3048 steps), batch order reshuffled each epoch (`torch.Generator().manual_seed(epoch)`); DistMuonAdamW (Polar Express 5 steps, lr multiplier 0.8, 3-phase WD `0.8 -> 0.1 -> 1.25`, warmdown ratio 0.6) + EMA (`update_ema_every=10`, `ema_decay_per_epoch=0.15`) + SWA cosine LR cycling over last 4 epochs (`swa_last_epochs=4`) with recency-weighted epoch checkpoint averaging; bf16 autocast; FA3 (`varunneal/flash-attention-3`) with SDPA fallback; seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `DataLoader` builds `prepare_data.py`'s sequences in memory from `<data>/{train,dev}/tokens.bin` (`uint32`) and `offsets.npy` (`_swe_pretrain_sequences`): train selects whole sessions in `np.random.default_rng(0).permutation(N)` order up to 100,000,000 tokens (`NC.slowrun_subset`: 2,297 sessions, 99,967,098 tokens), splits sessions > 32,768 into consecutive chunks (`NC.chunk_offsets`), cuts into consecutive 32,769-token sequences, and shuffles with `RandomState(43)`; validation takes the first 10,000,000 tokens of `dev/tokens.bin`, cuts into 32,769-token sequences, and shuffles with `RandomState(42)`. `--data/--out/--seed` are added; seed is `42 + --seed` (`--seed 0` = 42).
2. Vocab 128,256 (`NC.VOCAB`) in place of tiktoken GPT-2's 50,257 (already a multiple of 64). `token_bytes` (validation BPB only) comes from the Marin ByteLevel BPE tokenizer (`_marin_token_bytes`; BOS 128000 and EOS 128001 count 0 bytes, as EOT did). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step (including EMA update). Training stops when the 900 s budget (= the tiny track's 15-minute cap) is spent.
4. Saving: after the loop (and the recipe's unconditional EMA / SWA recency-weighted checkpoint merge), rank 0 writes `<out>/{model.pt, config.json, tokenizer.json}` via `NC.save_ckpt` and cleans up temporary `tiny_ckpts/epoch_*.pt` files.
5. `model.py`: copies the recipe's model classes, uses the recipe's SDPA path for `flash_attn_func` (CPU- and GPU-capable), evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits`, runs under bf16 autocast on CUDA with `wte` in bf16 as in training, and exposes `load(ckpt_dir, device)` with `context = 32768`.
6. Compat fixes: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` (`kernels 0.19` offline compatibility on `torch 2.10.0+cu128`). `--device-batch-size` default set to `1` (`grad_accum_steps = 2` so `TOTAL_BATCH_SIZE = 524,288` is unchanged; `device_batch_size = 2` at `T = 32,768, V = 128,256` exceeds 80 GiB HBM3).
7. Wrap-around: none needed (multi-epoch over the 100M subset is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was 2048); `GPTConfig.sequence_len = 32768`.
   - Every attention window (`long_w`, `short_w` in `_compute_window_sizes`) = 32,768 tokens (full causal attention over 32K; `WINDOW_PATTERN = "SSSL"` stays so `use_key_offset` applies to the same layers; half-truncated RoPE base 10000 and dims unchanged).
   - Sessions > 32,768 tokens are split into consecutive chunks of at most 32,768 tokens (`NC.chunk_offsets`; BOS only at session starts; no interior tokens dropped).
   - Tokens per optimizer step stay `524,288` (`1 x 32,768` per GPU x 8 GPUs x `grad_accum_steps = 2`; 0% change).
   - Scoring: `model.py` `context = 32768` with `NC.chunked_logits`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 appends `(step, clock.total(), train_loss)` on GPU after every clocked step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after training ends.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), SWA cosine LR cycling over the last 4 epochs (`get_scheduled_lrm`, final floor `0.05`), 3-phase weight decay (`get_wd`: `0.8 -> 0.1 -> 1.25`), Muon momentum warmup (`get_muon_momentum`), per-epoch EMA decay (`get_ema_beta`), and 16-epoch boundaries (`get_progress_epoch`: per-epoch batch reshuffle `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA checkpoint saving/averaging over the last 4 epochs) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))` (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA, and SWA checkpoint-average evaluations on 10M `dev/tokens.bin` tokens outside the clock (they do not select between candidates; `orig_model` follows the recipe's deterministic EMA -> SWA merge path).
GPT-2-tied parts: tiktoken and the EOT 0-byte rule (replaced with Marin tokenizer and BOS/EOS 0-byte rule).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
