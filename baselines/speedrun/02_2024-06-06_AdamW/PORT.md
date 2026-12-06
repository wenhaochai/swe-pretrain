# Speedrun #2: 2024-06-06_AdamW (Tuned learning rate & rotary embeddings, 31.4 min), SWE-PreTrain port (32K context lock)

- Record: Tuned learning rate & rotary embeddings (`2024-06-06_AdamW`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #02 (31.4 minutes)
- Date: 2024-06-06 (`06/06/24`)
- Contributors: @kellerjordan0
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/7751345 (commit `7751345`, `records/track_1_short/2024-06-06_AdamW/f66d43d7-e449-4029-8adf-e8537bab49ea.log`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, commit `7751345` (2024-06-06), file `train_gpt2.py`
  (saved as `orig_train.py`; its git blob equals the file at commits 7751345, 8c7a4dd, 3e48a54 of that day) and
  `run.sh` (saved as `orig_run.sh`). The record dir holds only an llm.c-format log (`s:<step> trl/tel:<loss>`), no
  source. Its README: batch 2^19 tokens, ~5B tokens, lr 0.0018, warmup ~250, warmdown ~2000, betas (0.9, 0.95); this
  matches run.sh at 7751345 (warmup 256, warmdown 2048, 9536 iterations).
- Recipe: GPT-2 d12 (12 layers, 12 heads, 768 wide, RoPE, RMSNorm, tied embeddings, GELU), seq 1024, 64 seqs per GPU x 8
  GPUs = 524,288 tokens per step, 9536 steps (5.0B tokens), AdamW lr 0.0018, wd 0.1, per-parameter gradient
  normalisation, bf16 autocast, torch.compile. Unseeded.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir and memory-map its `tokens.bin`
   (uint32 Marin ids) as one shard; the loader's glob takes the dir as the only file. Batching is the recipe's own:
   each rank reads contiguous B*T+1 tokens at offset rank*B*T, no document alignment (SWE-PreTrain sessions start with BOS
   128000 and end with EOS 128001 in place of GPT-2's EOT separator). The default arguments become run.sh's values;
   `--data/--out/--seed` are added for the judge (`--seed` is accepted and unused: the record is unseeded).
2. Vocab 128256 in place of 50257 in the four model configs. The recipe does not pad (50257 used as is); 128256 is a
   multiple of 128 anyway.
3. SWE-PreTrain clock: `clock.start()` at TRAINING SECTION BEGIN, `clock.stop()` at its end; the loop breaks when the clock
   says the budget is spent. The first clocked step holds torch.compile (as the record's own timing did).
4. Saving: the periodic and final `torch.save(logs/...)` are replaced by `save_ckpt(--out)` on rank 0 after the loop
   (model.pt fp32, config.json, tokenizer.json).
5. model.py: the record's Rotary/attention/MLP/Block/GPT classes copied unchanged, plus `logits_full()` (the training
   forward without the last-position shortcut, using `NC.chunked_logits` on `lm_head`) and `load()`. Scoring runs under
   bf16 autocast on GPU, as training does. Context 32768 (`docs/PORTING_32K.md`).
6. Compat fixes: none needed.
7. Wrap-around: 9536 x 524,288 = 5.0B tokens > 2.07B tokens in train/tokens.bin (2.4 passes). The recipe's own
   `advance()` wraps to the first shard; with one shard it restarts at the start of tokens.bin. No code change.
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32768` and `GPTConfig.block_size = 32768` (was `1024`).
   - `batch_size = 2` sequences per GPU (was `64`), so tokens per optimizer step across 8 GPUs stay
     `2 x 32,768 x 8 = 524,288` (unchanged, 0% change).
   - Full causal attention across all 32,768 tokens (`is_causal=True`); RoPE base 10000 and head dim 64 unchanged.
   - Data: contiguous slices of `tokens.bin` with no dropped tokens.
   - Scoring: `model.py` `context = 32768`, head computed row-chunked via `NC.chunked_logits`.
   - Validation: `--val_loss_every` defaults to `0` (per `docs/PORTING_32K.md`, removed because `#2` runs validation in fp32
     without autocast and 76 passes at 32K cost ~2,687 s of unclocked wall time while training nothing).
9. training-loss log (`docs/PORTING_32K.md`): after `clock.stop()` on every step, rank 0 appends `(clock.steps(), clock.total(),
   loss.detach())` to an in-memory list (keeping the scalar tensor on GPU during the loop; `#2` does not all-reduce
   training loss across ranks) and writes all 9,536 points to `<out>/train_curve.jsonl` after the loop with
   `NC.log_train_point`.

GPT-2-tied parts: none.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
