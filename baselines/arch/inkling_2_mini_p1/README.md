# `inkling_2_mini_p1`: Inkling 2 Mini Single-Pass (`loop_num_passes = 1`, Dense)

12-layer dense adaptation of Thinking Machines Lab's Inkling 2 Mini executed with `loop_num_passes = 1` (no core recurrence: 3 prelude + 6 core + 3 coda = 12 logical layer visits per token), preserving 5:1 sliding-window (1,024) / full (32,768) causal per-document attention, 6:2 GQA (`head_dim = 64`), Q/K L2 norm clipping, 4-tap static and dynamic causal short convolutions, input-conditioned relative lag bias (`d_rel = 16`, `rel_extent = 1,024`, no RoPE), per-token attention sinks, sigmoid output gate, Block Attention Residuals (`block_size = 3`), and dense Softcapped SwiGLU (`inter = 672`).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/inkling_2_mini_p1 \
    --data ./swe_pretrain_data --out ./runs/inkling_2_mini_p1
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,772,352 (22.77M)` |
| Total parameters | `154,106,496 (154.11M)` |
| Compute at 32K context | `0.729 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `4,329.24 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.175911`** (`0.1759`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License (`Copyright (c) 2026 SWE-PreTrain authors`; `NextTransformer` reference `Copyright (c) 2026 NextTransformer contributors`) and Apache License 2.0 (`thinkingmachines/Inkling-2-Mini`, Thinking Machines Lab, Inc.; `huggingface/transformers` `inkling2_loop`, `Copyright 2026 the HuggingFace Team`; see [`../../../LICENSES/Apache-2.0.txt`](../../../LICENSES/Apache-2.0.txt)).
