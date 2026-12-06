# `qwen3_plus_unet_skips`: Qwen3 130M + Speedrun U-Net Skip Connections

Single-component ablation adding symmetric encoder-to-decoder U-net skip connections with learned sigmoid scalar gates (`skip_weights` of shape `(3,)`, initialized to `-1.5`, pairing layers `2 -> 3`, `1 -> 4`, `0 -> 5`) from `modded-nanogpt` to `baselines/qwen3_130m`.

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/qwen3_plus_unet_skips \
    --data ./swe_pretrain_data --out ./runs/qwen3_plus_unet_skips
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,820,099 (22.82M)` |
| Total parameters | `154,154,243 (154.15M)` |
| Compute at 32K context | `1.135 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `941.97 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.203440`** (`0.2034`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors; speedrun component adapted from `modded-nanogpt`, MIT License, Copyright (c) 2024 Keller Jordan (record contributors `@brendanh0gan`, `@classiclarryd`, `@akash5474`).
