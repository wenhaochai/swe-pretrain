# `qwen3_plus_softcap`: Qwen3 130M + Speedrun Asymmetric Logit Soft-Capping

Single-component ablation adding asymmetric sigmoid logit soft-capping (`logits = 23 * sigmoid((raw_logits + 5) / 7.5)`, zero extra parameters) from `modded-nanogpt` to `baselines/qwen3_130m` identically across training (`ChunkedCE` with exact chain-rule backward), in-trainer validation (`evaluate`), and harness scoring (`model.py`).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/qwen3_plus_softcap \
    --data ./swe_pretrain_data --out ./runs/qwen3_plus_softcap
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,820,096 (22.82M)` |
| Total parameters | `154,154,240 (154.15M)` |
| Compute at 32K context | `1.135 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `967.48 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.198677`** (`0.1987`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors; speedrun component adapted from `modded-nanogpt`, MIT License, Copyright (c) 2024 Keller Jordan (record contributors `@classiclarryd`, `@DevenPzak`).
