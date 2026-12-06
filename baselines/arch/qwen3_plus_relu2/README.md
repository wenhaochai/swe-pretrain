# `qwen3_plus_relu2`: Qwen3 130M + Speedrun Iso-Parameter ReLU^2 MLP

Single-component ablation replacing the 3-matrix SwiGLU FFN (`inter = 1,792`) in `baselines/qwen3_130m` with the 2-matrix `ReLU^2` FFN (`c_proj(relu(c_fc(h))^2)`) from `modded-nanogpt` at `inter = 2,688` (`= 3 * 1,792 / 2`), matching the Qwen3 baseline to the exact single parameter (`22,820,096` non-embedding) and single FLOP (`1.135` GFLOPs/token).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/qwen3_plus_relu2 \
    --data ./swe_pretrain_data --out ./runs/qwen3_plus_relu2
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,820,096 (22.82M)` |
| Total parameters | `154,154,240 (154.15M)` |
| Compute at 32K context | `1.135 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `927.53 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.206099`** (`0.2061`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors; speedrun component adapted from `modded-nanogpt`, MIT License, Copyright (c) 2024 Keller Jordan (record contributors `@Grad62304977`, `@kellerjordan0`, `@andrewbriand8`, `@Joshrav21`, `@DevenPzak`).
