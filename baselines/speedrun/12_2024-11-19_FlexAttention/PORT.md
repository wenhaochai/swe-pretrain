# Speedrun #12: 2024-11-19_FlexAttention (1024-ctx dense causal attention -> 64K-ctx FlexAttention, 5.03 min), SWE-PreTrain port (32K context lock)

- Record: 1024-ctx dense causal attention → 64K-ctx FlexAttention (`2024-11-19_FlexAttention`)
- Track and number: modded-nanogpt Speedrun (Track 1 short), #12 (5.03 minutes)
- Date: 2024-11-19 (`11/19/24`)
- Contributors: @KoszarskyB
- Source: https://github.com/KellerJordan/modded-nanogpt/commit/ebce774 (commit `ebce774`, `records/track_1_short/2024-11-19_FlexAttention/8384493d-dba9-4991-b16b-8696953f5e6d.txt`)
- Upstream licence: MIT, Copyright (c) 2024 Keller Jordan

## Original

- Repo: https://github.com/KellerJordan/modded-nanogpt, record log
  `records/track_1_short/2024-11-19_FlexAttention/8384493d-dba9-4991-b16b-8696953f5e6d.txt` (added in commit `ebce774`). The log begins with the full train_gpt2.py source; `orig_train.py` is that source (identical to the log's
  first 575 lines after the leading `====` line). Logged run: torch 2.6.0.dev20241119, val loss 3.2783 at 1875 steps.
- Recipe: 12 layers, 6 heads of 128, 768 wide, U-net skips, value residual, QK norm, ReLU^2, logit softcap 30,
  zero-init projections; FlexAttention with a document-causal 1024-token sliding window over one 64K-token sequence
  per GPU (8 x 65,536 = 524,288 tokens per step); 1875 steps (983M tokens); Muon (lr 0.04) + Adam for embeddings,
  head and scalars; warmdown 562 steps. Unseeded.

## Port changes (full diff in `PORT.diff`)

1. Data loader. `_peek_data_shard` / `_load_data_shard` accept a SWE-PreTrain split dir and memory-map `tokens.bin` (uint32)
   as one shard; batching is the recipe's (contiguous `T` tokens per rank, no alignment). The document mask uses
   `idx == 128000` (BOS, the first token of every session) in place of `idx == 50256`. argparse for
   `--data/--out/--seed` is added after the `Hyperparameters` dataclass (all other hyperparameters unchanged; `--seed`
   unused: the record is unseeded).
2. Vocab 128256 in place of 50304 (the recipe pads 50257 to a multiple of 128; 128256 is one).
3. SWE-PreTrain clock around the TRAINING SECTION. If the budget were spent early the loop sets num_iterations to the next
   step so the recipe's last-step validation and save run (never reached with 3600 s).
4. Saving: the last-step `torch.save(logs/<run>/state_step*.pt)` (weights + optimizer state) becomes `save_ckpt(--out)`
   of the weights.
5. model.py: the record's classes copied; scoring replaces `flex_attention(..., block_mask)` with
   `F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>)` built from the same mask_mod (causal, same
   document, window 32768 under the 32K lock): the same function, and it runs on CPU. Head + softcap computed via
   `NC.chunked_logits`. Context 32768 (`docs/PORTING_32K.md`). Dtypes as in training (bf16 model, fp32 CastedLinear weights
   cast to bf16 at use).
6. Compat fixes: none needed so far (torch 2.10 keeps `create_block_mask(..., _compile=True)`).
7. Wrap-around: not needed (983M < 2.07B tokens).
8. 32K lock (`docs/PORTING_32K.md`):
   - `sequence_length = 32 * 1024` (`32,768`, was `64 * 1024`).
   - `batch_size = 16` sequences per step (`device_batch_size = 1`, `train_accumulation_steps = 2` across 8 GPUs; was
     `batch_size = 8` at 64K), keeping `16 x 32,768 = 524,288` tokens per optimizer step unchanged (0% change).
   - FlexAttention document-causal `window_mask` raised to `q_idx - kv_idx < 32768` (was `1024`) from step 0; document
     mask `docs[q_idx] == docs[kv_idx]` (`idx == 128000`) and RoPE base 10000 / head dim 128 stay unchanged.
   - Data: contiguous 32,768-token slices of `tokens.bin` with no dropped tokens.
   - Scoring: `model.py` `context = 32768`, head + softcap computed row-chunked via `NC.chunked_logits`.
9. training-loss log (`docs/PORTING_32K.md`): each microbatch's detached loss tensor is collected during the step; after
   `clock.stop()`, rank 0 records `(clock.steps(), clock.total(), mean_step_loss)` on GPU (the recipe comments out
   rank all-reduce of `train_loss`) and writes all 1,875 points to `<out>/train_curve.jsonl` after the loop with
   `NC.log_train_point`.

Validation stays: every 125 steps, `10,485,760` tokens (`40 x 32K` across 8 GPUs) of `dev/tokens.bin`, outside the clock.
GPT-2-tied parts: the EOT id of the document mask (re-pointed to BOS).

## Upstream MIT License Notice

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
