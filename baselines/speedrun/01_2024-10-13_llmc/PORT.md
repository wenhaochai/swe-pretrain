# Speedrun #1: 2024-10-13_llmc (llm.c baseline, 45 min)

- Record: llm.c baseline (`2024-10-13_llmc`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #01 (45 minutes)
- Date: 2024-05-28 (`05/28/24` in modded-nanogpt README; record directory `2024-10-13_llmc`)
- Contributors: @karpathy, llm.c contributors (Andrej Karpathy; benchmark curated by Keller Jordan, @kellerjordan0)
- Source: https://github.com/karpathy/llm.c/tree/7ecd890 (commit `7ecd890`: `train_gpt2.py`, `scripts/run_gpt2_124M.sh`, `scripts/pyrun_gpt2_124M.sh`, saved verbatim as `orig_train.py`, `orig_run.sh`, `orig_pyrun.sh`) and https://github.com/KellerJordan/modded-nanogpt/commit/8ab318c (commit `8ab318c`, `records/track_1_short/2024-10-13_llmc/main.log`)
- Upstream licence: MIT, Copyright (c) 2024 Andrej Karpathy (`llm.c`); MIT, Copyright (c) 2024 Keller Jordan (`modded-nanogpt`)

## Original recipe

GPT-2 `d12` (12 layers, 12 heads, embedding width 768, learned absolute position embeddings `wpe`, LayerNorm with bias, Linear with bias, OpenAI `NewGELU`, tied `wte`/`lm_head`), 524,288 tokens per optimizer step across 8 GPUs, 19,560 steps (10.26B tokens), AdamW (`ZeroRedundancyOptimizer` stage 1, `fused=True`) max lr 0.0006, linear warmup 700 steps, cosine decay to 0.0, betas (0.9, 0.95), weight decay 0.1 on >=2D tensors, global grad-norm clip 1.0, bf16 autocast, PyTorch SDPA flash attention, `torch.compile` (`coordinate_descent_tuning = True`), base seed 42.

## Port changes (diff in `PORT.diff`)

1. **Data loader**: `_peek_data_shard` and `_load_data_shard` accept a SWE-PreTrain split directory and memory-map its `tokens.bin` (uint32 Marin token ids) as one shard; `DistributedDataLoader` reads contiguous `B*T+1` slices per rank at offset `rank*B*T` and wraps around across passes via `advance()`. CLI defaults match the logged 124M run; `--data`, `--out`, and `--seed` are added (`42 + args.seed` seeds torch, CUDA, and `GPT.init_rng`).
2. **Vocabulary**: `vocab_size = 128256` (`NC.VOCAB`, already a multiple of 128) in place of 50,257.
3. **Training clock**: `swe_pretrain.clock` wraps each training step (`clock.start()` before `zero_grad`, `clock.stop()` after `optimizer.step()`); validation and checkpointing run outside the clock.
4. **Checkpoint saving**: `NC.save_ckpt(args.out, ...)` on rank 0 writes `model.pt` (fp32), `config.json`, and `tokenizer.json`.
5. **Scoring interface (`model.py`)**: exposes `GPT` with `logits_full()` (row-chunked `NC.chunked_logits` to keep 32K x 128K fp32 logit memory bounded) and `load()` under bf16 autocast on CUDA with `context = 32768`.
6. **Compatibility fixes**:
   - Guard `import tiktoken` behind `args.write_tensors or args.sample_every > 0` (both 0 in the recipe) for offline execution; upstream `GPT.from_pretrained` (`transformers`) also remains unused in the recipe.
   - Skip registering the unused `[1, 1, block_size, block_size]` dense causal mask buffer when `FLASH == 1`.
   - Run validation under `with ctx:` (bf16 autocast, matching training) and reduce `val_loss` across ranks with `dist.all_reduce`.
7. **32K context lock**:
   - `sequence_length = 32768` and `GPTConfig.block_size = 32768` (was 1,024), with full causal attention across all 32,768 positions.
   - `batch_size = 1` per GPU (`grad_accum_steps = 2`), keeping `total_batch_size = 524,288` tokens per step (0% change from the original 524,288 tokens per step). `val_max_steps = 40` keeps 10,485,760 validation tokens per evaluation.
   - Contiguous token stream with zero dropped tokens.
8. **Training-loss log**: rank 0 records `(clock.steps(), clock.total(), lossf)` right after `clock.stop()` (`lossf` in nats/token, averaged across `grad_accum_steps` and ranks) and writes all steps once to `<out>/train_curve.jsonl` via `NC.log_train_point`.
9. **Checkpoint and resume**: every ~20 minutes of training (and on `SIGTERM`), rank 0 consolidates `ZeroRedundancyOptimizer` state, gathers per-rank data-loader positions and RNG states (`random`, `numpy`, CPU, CUDA), and atomically writes model, optimizer, next step, loader state, RNG state, clock state, and `train_curve` history to `<out>/resume/ckpt.pt`. On startup, if `<out>/resume/ckpt.pt` exists, all ranks restore state (keeping fused AdamW step tensors on device) and `NC.resume_clock` trims any uncheckpointed tail in `<out>/clock.jsonl` and reopens it in append mode so `clock.total()` and `train_curve.jsonl` continue seamlessly with every step recorded once.

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
