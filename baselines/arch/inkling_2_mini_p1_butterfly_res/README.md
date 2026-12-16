# `inkling_2_mini_p1_butterfly_res`: Inkling 2 Mini Single-Pass + ButterflyRes $\mathrm{SO}(8)$

Controlled iso-parameter architecture ablation adding **ButterflyRes** (strictly token-wise 8-stream orthogonal working memory via 3-stage, 12-angle hypercube Butterfly-Givens $\mathrm{SO}(8)$ rotations, `bf_streams = 8`, `bf_groups = 8`, `bf_rank = 24`, 3-role $Q/K/V$ Attention reads + 1-role MLP read) on top of [`inkling_2_mini_p1`](../inkling_2_mini_p1/) (`loop_num_passes = 1`). To stay strictly iso-parameter, the SwiGLU intermediate width is reduced from `inter = 672` to `inter = 624`, giving strictly fewer non-embedding parameters than the baseline (`22.69M` vs `22.77M`).

Upstream ButterflyRes implementation & audited 49B NextTransformer plugin: [`yanghu819/butterflyres`](https://github.com/yanghu819/butterflyres).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/inkling_2_mini_p1_butterfly_res \
    --data ./swe_pretrain_data --out ./runs/inkling_2_mini_p1_butterfly_res
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`, `--seed 0`)

| Metric / Property | `inkling_2_mini_p1` (Upstream H100) | `inkling_2_mini_p1_butterfly_res` (8×H200) |
|---|---:|---:|
| Non-embedding parameters | `22,772,352 (22.77M)` | **`22,694,528 (22.69M)`** (`-77.8K`) |
| Total parameters | `154,106,496 (154.11M)` | **`154,028,672 (154.03M)`** |
| Planned steps (`--seed 0`) | `4,959` (`2.60B` tokens) | `4,959` (`2.60B` tokens) |
| Clocked training time | `4,329.24 s` (`8xH100 80GB`) | `3,881.64 s` (`8xH200 141GB`, `torch 2.9.1+cu128`) |
| Judge checks (`ok / causal / roundtrip / offsets`) | `true / 0.0 / true / true` | `true / 0.0 / true / true` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | `0.175911` | **`0.174682`** (`-0.001229`) |
| `dev_bpb` / `dev_bpb_reply` / `dev_bpb_tool_call` | — | `0.170442` / `0.293279` / `0.153569` |

*Note:* Single-seed (`--seed 0`) evaluation run under the unchanged `swe_pretrain.judge` harness on `8xH200 141GB` (`torch 2.9.1+cu128`); clocked wall-clock seconds are reported for `8xH200` and are not directly comparable to `8xH100` timings.

## License

MIT License (`Copyright (c) 2026 SWE-PreTrain authors`, ButterflyRes `Copyright (c) 2026 yanghu819`, `NextTransformer` reference `Copyright (c) 2026 NextTransformer contributors`) and Apache License 2.0 (`thinkingmachines/Inkling-2-Mini`, Thinking Machines Lab, Inc.; `huggingface/transformers` `inkling2_loop`, `Copyright 2026 the HuggingFace Team`; see [`../../../LICENSES/Apache-2.0.txt`](../../../LICENSES/Apache-2.0.txt)).
