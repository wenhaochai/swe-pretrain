# 32,768-Token Context Lock Specification (`PORTING_32K`)

Upstream historical pretraining recipes from [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) (`speedrun`) and [`slowrun`](https://github.com/qlabs-eng/slowrun) (`slowrun_tiny`, `slowrun_limited`, `slowrun_twohour`) originally train at short context lengths (1,024–3,072 tokens). Because SWE-PreTrain coding-agent trajectories average ~43,000 tokens and 63.3% of `dev` tool-argument bytes appear verbatim earlier in the same session, all historical ports under `baselines/speedrun/` and `baselines/slowrun_*/` apply a uniform **32,768-token context lock** while preserving every other algorithmic choice of the upstream recipe.

---

## 1. Context Lock Rules

1. **Sequence length (`32,768`):** Every training sequence length, block size, and maximum document cap (`train_max_seq_len`, `block_size`, `sequence_length`, `T`) is fixed to `32,768` tokens from step 0.
2. **Full 32K causal attention:** Sliding, short, and long attention windows and progressive window/length schedules are locked to `32,768` tokens from step 0. Recipes that isolate packed documents with a document mask retain their document mask across session boundaries. Each recipe keeps its original RoPE base and rotary dimensions.
3. **Zero dropped interior tokens:** Sessions longer than `32,768` tokens are split into consecutive chunks of at most `32,768` tokens (`BOS = 128000` appears only at the true start of each session; `EOS = 128001` marks session ends). Shorter sessions and chunks are packed in the recipe's own document order (sequential or shuffled) using the recipe's own batch/BOS aligner.
4. **Tokens per optimizer step preserved:** Per-GPU micro-batch size and gradient accumulation are adjusted so global tokens per optimizer step (`sequences_per_step * 32,768`) match the upstream recipe (rounded to whole 32K sequences per GPU, minimum 1 sequence per GPU; any rounding delta is documented in `PORT.md`). Model architecture, optimizer, precision, LR/WD/momentum hyperparameters, and weight averaging remain unchanged.
5. **Vocabulary (`128,256`):** GPT-2's 50,257 vocabulary is replaced by the 128,256-token SWE-PreTrain tokenizer (`NC.VOCAB`; padded only if the recipe pads to a larger power/multiple, with logits sliced back to `[:128256]` at scoring time).
6. **Scoring window (`32,768`):** Each port's `model.py` sets `context = 32768` and `bos_id = 128000` (evaluated by `swe_pretrain.bpb` over sliding windows of `L = min(M.context, 65536) - (1 if M.bos_id is not None else 0) = 32,767` tokens at stride `L // 2 = 16,383`, with `BOS` prepended on windows `k >= 1`) and uses `NC.chunked_logits` so fp32 logit projection stays bounded in GPU memory. See [`BASELINES.md`](BASELINES.md) for the per-record reproduction table.
7. **Track budget rules:**
   - **`baselines/speedrun/` (`modded-nanogpt` Track 1 short):** Runs the upstream record's exact step count without a wall/clock cap (`SWE_PRETRAIN_TRAIN_SECONDS` set above the run duration when reproducing full curves).
   - **`baselines/slowrun_tiny/`, `baselines/slowrun_limited/`, `baselines/slowrun_twohour/` (`slowrun` tracks):** Keep each track's clocked budget (`900.0 s` tiny, `3,600.0 s` limited, `7,200.0 s` two-hour) and the 100M-token session subset (`NC.slowrun_subset(offsets, 100_000_000, seed=0)`). Because 32K attention executes fewer steps inside the time cap than 2K attention, step- and epoch-indexed schedules map onto effective progress `p = min(1.0, max(step / num_iterations, clock.total() / budget))` so warmup, warmdown, and EMA/SWA/ensemble windows complete inside the cap.
8. **Per-step training curve:** Rank 0 logs `{"step", "train_seconds", "train_loss"}` (in nats/token) after every clocked step to `<out>/train_curve.jsonl` via `NC.log_train_point`.

---

## 2. Per-Port Directory Contents

Every port directory under `baselines/speedrun/<NN>_*/` and `baselines/slowrun_*/<NN>_*/` is a self-contained SWE-PreTrain submission directory containing:

- `orig_train.py` (plus `orig_run.sh`, `orig_README.md`, `orig_*_kernels.py` where applicable): Verbatim upstream source files under their original MIT licenses.
- `train.py`: Ported trainer implementing the SWE-PreTrain CLI (`--data`, `--out`, `--seed`) and `swe_pretrain.clock`.
- `model.py`: Standalone scoring entry point (`load(ckpt_dir, device) -> M`) matching `train.py`'s forward pass in eval mode (`|mean CE diff| <= 0.01` nats/token).
- `swe_pretrain_common.py`: Synced copy of `baselines/common/swe_pretrain_common.py`.
- `PORT.md` & `PORT.diff`: Structured documentation of upstream authorship/commit/license and every adaptation hunk.
