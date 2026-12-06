# `inkling_2_mini_p1_nope`: Inkling 2 Mini Single-Pass NoPE (No Relative Lag Bias, Dense)

Positional-encoding knockout (`NoPE`) of `inkling_2_mini_p1` (`loop_num_passes = 1`, 12 physical layers): removes the input-conditioned per-head relative lag bias (`rel_linear`, `rel_scale`, `rel_proj` over `rel_extent = 1,024`, `-787,584` parameters) without substituting RoPE, leaving causal masking, 1,024-token sliding windows, 4-tap causal short convolutions, and full-layer logarithmic query scaling (`> 8,192`) as the only position-sensitive mechanisms.

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/inkling_2_mini_p1_nope \
    --data ./swe_pretrain_data --out ./runs/inkling_2_mini_p1_nope
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `21,984,768 (21.98M)` |
| Total parameters | `153,318,912 (153.32M)` |
| Compute at 32K context | `0.718 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `2,480.01 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.187686`** (`0.1877`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License (`Copyright (c) 2026 SWE-PreTrain authors`; `NextTransformer` reference `Copyright (c) 2026 NextTransformer contributors`) and Apache License 2.0 (`thinkingmachines/Inkling-2-Mini`, Thinking Machines Lab, Inc.; `huggingface/transformers` `inkling2_loop`, `Copyright 2026 the HuggingFace Team`; see [`../../../LICENSES/Apache-2.0.txt`](../../../LICENSES/Apache-2.0.txt)).
