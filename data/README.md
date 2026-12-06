# Building the SWE-PreTrain Public Development Dataset

This directory contains the scripts that build the SWE-PreTrain public development splits (`train` and `dev`) from upstream Hugging Face sources.

## Step-by-Step Build

```bash
pip install -e .

# 1. Fetch raw Open-SWE-Traces v1.1 Flash parquet files and the default tokenizer
python data/download_dev.py \
    --raw-dir ./raw_data \
    --tokenizer-dir ./swe_pretrain_data/tokenizer

# 2. Normalize raw OpenHands parquet rows into structured JSONL records
python data/convert.py \
    --source flash \
    --raw-dir ./raw_data \
    --out-dir ./work

# 3. Partition by repository, render chat sessions, and tokenize
python data/build_splits_fast.py \
    --work-dir ./work \
    --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
    --out ./swe_pretrain_data \
    --workers 16
```

`build_splits.py` is the single-pass reference implementation; `build_splits_fast.py` is a multiprocessing drop-in replacement that emits identical records, token buffers, and cumulative offsets.

## Resulting Directory Layout

```text
swe_pretrain_data/
├── tokenizer/
│   ├── tokenizer.json          # 128,256-vocab BPE tokenizer (BOS 128000, EOS 128001)
│   ├── LICENSE                 # Meta Llama 3 Community License
│   └── NOTICE                  # Meta Llama 3 attribution notice
├── train/
│   ├── traces.jsonl.gz         # 48,035 normalized structured trajectories (3,447 repos)
│   ├── sessions.jsonl.gz       # {id, text, ...metadata} rendered in chat format
│   ├── tokens.bin              # uint32 token stream (2,067,548,737 tokens)
│   ├── offsets.npy             # int64 [48035, 2] [start, end) session spans in tokens.bin
│   └── stats.json              # Split summary statistics
├── dev/
│   ├── traces.jsonl.gz         # 495 resolved trajectories (66 disjoint repos, <= 1 per task)
│   ├── sessions.jsonl.gz       # Rendered text scored by swe_pretrain.score / swe_pretrain.judge
│   ├── tokens.bin              # uint32 token stream (16,191,950 tokens)
│   ├── offsets.npy             # int64 [495, 2] [start, end) session spans in tokens.bin
│   └── stats.json              # Split summary statistics
└── dropped.json                # Counts of dropped malformed trajectories
```

See [`../docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md) for the exact record schema, chat template grammar, and `ARGS_RE` scored argument span definition, and [`../DATA_LICENSE.md`](../DATA_LICENSE.md) for upstream CC BY 4.0 attribution.
