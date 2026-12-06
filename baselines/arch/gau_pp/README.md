# `gau_pp`: GAU++ (Multi-Head Hybrid GAU + SwiGLU)

6-layer, 512-wide (`22.93M` non-embedding parameters) eager PyTorch port of the multi-head hybrid GAU (`MHGAU`) trunk discovered by the SWE-PreTrain speedrun autoresearch agents: 8 heads of 64 with 2 SiLU gate groups per head, LexMix-V value embeddings from normed token embeddings `x0`, partial RoPE (`32/64` dims, `theta = 1e6`) at in-document positions, learned linear/log key-position recency dims, Holo-PPM complex leaky-state recurrence + AtomBridge on dims `32..63`, sliding-window schedule `(1024, 2048, 4096, 8192, 2048, full)` via FlashAttention-3 varlen, IsoCTW log-RMS gating with diagonal `beta V` bypass, symmetric U-net skips, and a SwiGLU FFN (`mlp_dim = 1,120`) per layer.

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/gau_pp \
    --data ./swe_pretrain_data --out ./runs/gau_pp
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,927,103 (22.93M)` |
| Total parameters | `154,261,247 (154.26M)` |
| Compute at 32K context | `0.730 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `831.75 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.186260`** (`0.1863`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors.
