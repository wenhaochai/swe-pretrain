# `gau_pp_ds_butterfly_res`: GAU++ DualSurface + ButterflyRes $\mathrm{SO}(8)$

Controlled iso-parameter architecture ablation adding **ButterflyRes** (`bf_streams = 8`, `bf_groups = 8`, `bf_rank = 40`, 3-role $Q/K/V$ + 1-role MLP) to [`gau_pp_ds`](../gau_pp_ds/). To stay strictly iso-parameter, `mlp_dim` is reduced from `1120` to `1056` (`22.89M` vs `22.93M` non-embedding parameters).

Upstream ButterflyRes implementation: [`yanghu819/butterflyres`](https://github.com/yanghu819/butterflyres).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/gau_pp_ds_butterfly_res \
    --data ./swe_pretrain_data --out ./runs/gau_pp_ds_butterfly_res
```

## Architecture Ablation Summary (`4,959` Steps, `2.60B` Tokens, `--seed 0`, `8xH200 141GB`)

| Metric / Property | `gau_pp_ds` (Same-HW `8xH200`) | `gau_pp_ds_butterfly_res` (`8xH200`) |
|---|---:|---:|
| Non-embedding parameters | `22,927,103 (22.93M)` | **`22,891,263 (22.89M)`** (`-35.8K`) |
| Total parameters | `154,261,247 (154.26M)` | **`154,225,407 (154.23M)`** |
| Clocked training time (`8xH200`) | `785.29 s` | `1,293.19 s` |
| Judge checks (`ok / causal / roundtrip / offsets`) | `true / 0.0 / true / true` | `true / 0.0 / true / true` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | `0.182348` *(H100 ref `0.182232`)* | **`0.182201`** (`-0.000147`) |
| `dev_bpb` / `dev_bpb_tool_call` | `0.178280` / `0.160323` | **`0.178145`** / **`0.160159`** |

## License

MIT License (`Copyright (c) 2026 SWE-PreTrain authors`, ButterflyRes `Copyright (c) 2026 yanghu819`).
