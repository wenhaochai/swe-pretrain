# Slowrun tiny #10: Add document-level shuffling (val loss 3.332, 14.7 min), SWE-PreTrain port (32K context lock)

- Record: Add document-level shuffling
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #10 (val loss 3.332, 14.7 mins)
- Date: 2026-04-24 (`04/24/26`)
- Contributors: @samacqua
- Source: https://github.com/qlabs-eng/slowrun/blob/a4732774888d535f681295de4ef1c66a57a3cc60/tiny/train.py (commit `a473277488`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `a4732774888d535f681295de4ef1c66a57a3cc60` ("15' + 1 hour record: Document-level shuffling (#76)", 2026-04-24), by `@samacqua`, file `tiny/train.py` (saved verbatim as `orig_train.py`).
- Data prep: `prepare_data.py` at the same commit (stores flat `tokens` + `doc_starts` for 100M train / 10M val tokens with `TRAIN_SHUFFLE_SEED = 43`, `VAL_SHUFFLE_SEED = 42`).
- Recipe: same 16-layer, 1024-wide U-Net SwiGLU Transformer, DistMuonAdamW (`0.8 -> 0.1 -> 1.25` WD, warmdown 0.6, lr multiplier 0.8), EMA, and 4-epoch SWA + recency-weighted checkpoint averaging as #9, plus per-epoch document-level shuffling (`doc_shuffle=True`: reshuffles `doc_tokens` with `torch.Generator().manual_seed(epoch)`, re-concatenates into `(T+1)` sequences, and permutes sequences with `manual_seed(epoch + 1000)`); batch 524,288 tokens; 16 epochs; seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader. When given a SWE-PreTrain split dir, `DataLoader` builds `self.doc_tokens` and `self.default_shuffle_seed` from `tokens.bin` + `offsets.npy` (`_swe_pretrain_docs`): train takes the 100M-token session subset (`NC.slowrun_subset`: 2,297 sessions, 99,967,098 tokens) and splits sessions > 32,768 into consecutive `<= 32,768` chunks (`NC.chunk_offsets`; each chunk is a document in `doc_tokens`, BOS 128000 only at session starts, `default_shuffle_seed = 43`); validation takes the first 10,000,000 tokens of `dev/tokens.bin` chunked at 32,768 (`default_shuffle_seed = 42`, `doc_shuffle=False`). `BOS_ID = 128000` (`NC.BOS`) replaces `50256`. `--data/--out/--seed` are added (`42 + --seed`).
2. Vocab 128,256 (`NC.VOCAB`) in place of 50,257 (already a multiple of 64). `token_bytes` (validation BPB only) comes from `_marin_token_bytes` (BOS/EOS = 0 bytes). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step. Training stops when the 900 s budget is spent.
4. Saving: replaces the final `torch.save(..., artifact_model_path)` with `NC.save_ckpt(args.out, ...)` on rank 0 and removes temporary `late_ckpt_paths` files.
5. `model.py`: copies the recipe's model classes, uses the SDPA path for `flash_attn_func`, evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits`, runs under bf16 autocast on CUDA with `wte` in bf16, and exposes `load(ckpt_dir, device)` with `context = 32768`.
6. Compat fixes: `_load_fa3()` loads `get_kernel('kernels-community/flash-attn3', version=1).flash_attn_interface` (`kernels 0.19` offline compatibility on `torch 2.10.0+cu128`). `--device-batch-size` default set to `1` (`grad_accum_steps = 2` -> `TOTAL_BATCH_SIZE = 524,288` unchanged, avoiding 80 GiB OOM at `B = 2`).
7. Wrap-around: none needed (multi-epoch document reshuffling over 100M tokens is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was 2048); `GPTConfig.sequence_len = 32768`.
   - Every attention window (`long_w`, `short_w` in `_compute_window_sizes`) = 32,768 tokens (`WINDOW_PATTERN = "SSSL"` retained for `use_key_offset`; half-truncated RoPE base 10000 and dims unchanged).
   - Sessions > 32,768 tokens are split into consecutive chunks of at most 32,768 tokens (`NC.chunk_offsets`), each treated as a document in `doc_tokens` with BOS only where the session has it; no interior tokens are dropped.
   - Tokens per optimizer step stay `524,288` (`1 x 32,768 x 8 x 2`; 0% change).
   - Scoring: `model.py` `context = 32768` with `NC.chunked_logits`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 appends `(step, clock.total(), train_loss)` on GPU after every clocked step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after training ends.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), SWA cosine LR cycling over the last 4 epochs (`get_scheduled_lrm`), 3-phase weight decay (`get_wd`: `0.8 -> 0.1 -> 1.25`), Muon momentum warmup (`get_muon_momentum`), per-epoch EMA decay (`get_ema_beta`), and 16-epoch boundaries (`get_progress_epoch`: per-epoch document reshuffle `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA checkpoint saving/averaging over the last 4 epochs) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))` (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA, and SWA checkpoint-average evaluations on 10M `dev/tokens.bin` tokens outside the clock (no candidate selection on validation; `orig_model` follows the recipe's unconditional EMA -> SWA merge).
GPT-2-tied parts: tiktoken, `BOS_ID = 50256`, and the EOT 0-byte rule (replaced with Marin tokenizer and `BOS = 128000` / `EOS = 128001`).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
