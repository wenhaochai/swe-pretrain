# Slowrun tiny #11: Add learnable XSA (val loss 3.329, 14.7 min), SWE-PreTrain port (32K context lock)

- Record: Add learnable XSA
- Track and number: NanoGPT Slowrun Tiny Track (15 min), #11 (val loss 3.329, 14.7 mins)
- Date: 2026-06-07 (`06/07/26`)
- Contributors: @LucaCerovaz
- Source: https://github.com/qlabs-eng/slowrun/blob/bcf188f2912479ad76e17b6589d69bed882fe525/tiny/train.py (commit `bcf188f291`)
- Upstream licence: MIT, Copyright (c) 2025 Q Labs (`slowrun`); MIT, Copyright (c) 2025 Andrej Karpathy (`nanochat`)

## Original

- Repo: https://github.com/qlabs-eng/slowrun, commit `bcf188f2912479ad76e17b6589d69bed882fe525` ("Add learnable XSA (#91)", 2026-06-07), by `@LucaCerovaz`, file `tiny/train.py` (saved verbatim as `orig_train.py`). Data prep: `prepare_data.py` at the same commit.
- Recipe: builds on #10 (16-layer, 1024-wide U-Net SwiGLU Transformer, per-epoch document shuffling, DistMuonAdamW, EMA, 4-epoch SWA + recency-weighted checkpoint averaging) and adds learnable Exclusive Self-Attention (`xsa_alphas` `[n_layer, n_head]` zero-inited, AdamW with `SCALAR_LR`, `xsa_mode="first6"` enabling XSA on layers 0-5, `xsa_eps=1e-4`), `max_train_steps=3040`, and `kernels-community/flash-attn3` v1 with SDPA fallback; batch 524,288 tokens; 16 epochs; seed 42.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `DataLoader` loads `<data>/{train,dev}/{tokens.bin,offsets.npy}` via `_swe_pretrain_docs`: train uses the 100M-token session subset (`NC.slowrun_subset`) chunked at 32,768 (`NC.chunk_offsets`; `default_shuffle_seed = 43`, `doc_shuffle=True`); validation uses the first 10M tokens of `dev/tokens.bin` chunked at 32,768 (`default_shuffle_seed = 42`, `doc_shuffle=False`). `BOS_ID = 128000` (`NC.BOS`) replaces `50256`. `--data/--out/--seed` are added (`42 + --seed`).
2. Vocab 128,256 (`NC.VOCAB`) in place of 50,257 (already a multiple of 64). `token_bytes` (validation BPB only) comes from `_marin_token_bytes` (BOS/EOS = 0 bytes). `import tiktoken` is removed.
3. SWE-PreTrain clock: `clock.init(args.out)` after `dist.init_process_group`; `clock.start()` / `clock.stop()` around each optimizer step. Training stops when the 900 s budget is spent (or `max_train_steps=3040`, whichever comes first).
4. Saving: replaces the final `torch.save(..., artifact_model_path)` with `NC.save_ckpt(args.out, ...)` on rank 0 and removes temporary `late_ckpt_paths` files.
5. `model.py`: copies the recipe's model classes (including `xsa_alphas` and `_xsa_enabled`), uses the SDPA path for `flash_attn_func`, evaluates `lm_head` + softcap in row chunks via `NC.chunked_logits`, runs under bf16 autocast on CUDA with `wte` in bf16, and exposes `load(ckpt_dir, device)` with `context = 32768`.
6. Compat fixes: `--device-batch-size` default set to `1` (`grad_accum_steps = 2` -> `TOTAL_BATCH_SIZE = 524,288` unchanged, avoiding 80 GiB OOM at `B = 2`).
7. Wrap-around: none needed (multi-epoch document reshuffling over 100M tokens is the recipe's own).
8. 32K lock (`docs/PORTING_32K.md`):
   - `MAX_SEQ_LEN = 32768` (was 2048); `GPTConfig.sequence_len = 32768`.
   - Every attention window (`long_w`, `short_w` in `_compute_window_sizes`) = 32,768 tokens (`WINDOW_PATTERN = "SSSL"` retained for `use_key_offset`; half-truncated RoPE base 10000 and dims unchanged).
   - Sessions > 32,768 tokens are split into consecutive chunks of at most 32,768 tokens (`NC.chunk_offsets`), each treated as a document in `doc_tokens` with BOS only where the session has it; no interior tokens are dropped.
   - Tokens per optimizer step stay `524,288` (`1 x 32,768 x 8 x 2`; 0% change).
   - Scoring: `model.py` `context = 32768` with `NC.chunked_logits`.
9. Training-loss log (`docs/PORTING_32K.md`): rank 0 appends `(step, clock.total(), train_loss)` on GPU after every clocked step and writes `<out>/train_curve.jsonl` via `NC.log_train_point` after training ends.
10. time-aware schedule (`docs/PORTING_32K.md`): LR warmdown (`get_lr_multiplier`), SWA cosine LR cycling over the last 4 epochs (`get_scheduled_lrm`), 3-phase weight decay (`get_wd`: `0.8 -> 0.1 -> 1.25`), Muon momentum warmup (`get_muon_momentum`), per-epoch EMA decay (`get_ema_beta`), and 16-epoch boundaries (`get_progress_epoch`: per-epoch document reshuffle `DataLoader.advance_to_epoch`, epoch-boundary validation, and SWA checkpoint saving/averaging over the last 4 epochs) follow effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))` (rank 0 `clock.total()` broadcast across DDP ranks); data order per step is unchanged.

Validation stays: initial, per-epoch, EMA, and SWA checkpoint-average evaluations on 10M `dev/tokens.bin` tokens outside the clock (no candidate selection on validation).
GPT-2-tied parts: tiktoken, `BOS_ID = 50256`, and the EOT 0-byte rule (replaced with Marin tokenizer and `BOS = 128000` / `EOS = 128001`).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
