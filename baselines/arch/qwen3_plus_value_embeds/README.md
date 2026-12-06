# `qwen3_plus_value_embeds`: Qwen3 130M + Speedrun Untied Token Value Embeddings

Single-component ablation adding five untied `128,256 x 512` token value-embedding tables (`+328.34M` embedding parameters) and per-head input-conditioned gates (`2 * sigmoid(Linear([h[:, :6], ve[:, :6]], ve_gate))`, `+480` non-embedding parameters on layers `1..5`) from `modded-nanogpt` to `baselines/qwen3_130m`, with sparse active-row gradient all-reduce across `embed` and all five `value_embeds`.

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/qwen3_plus_value_embeds \
    --data ./swe_pretrain_data --out ./runs/qwen3_plus_value_embeds
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,820,576 (22.82M)` |
| Total parameters | `482,490,080 (482.49M, incl. 5 x 128,256 x 512 value-embedding tables)` |
| Compute at 32K context | `1.135 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `984.29 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.196824`** (`0.1968`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors; speedrun component adapted from `modded-nanogpt`, MIT License, Copyright (c) 2024 Keller Jordan (record contributors `@KoszarskyB`, `@photon_mz`, `@sisovicm`).
