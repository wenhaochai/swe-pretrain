# `qwen3_plus_butterfly_res`: Qwen3 + ButterflyRes $\mathrm{SO}(8)$

Controlled iso-parameter architecture ablation adding **ButterflyRes** (`bf_streams = 8`, `bf_groups = 8`, `bf_rank = 40`, 3-role $Q/K/V$ Attention reads + 1-role MLP read) to the standard Qwen3 architecture ablation backbone (`128,256` BPE, `32,768` context, `4,959` steps). To stay strictly iso-parameter, FFN width is reduced to `inter = 1728` (`22.78M` vs `22.82M` non-embedding parameters).

Upstream ButterflyRes implementation: [`yanghu819/butterflyres`](https://github.com/yanghu819/butterflyres).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/qwen3_plus_butterfly_res \
    --data ./swe_pretrain_data --out ./runs/qwen3_plus_butterfly_res
```

## Architecture Ablation Summary (`4,959` Steps, `2.60B` Tokens, `--seed 0`, `8xH200 141GB`)

| Metric / Property | `qwen3_plus_unet_skips` (Same-HW `8xH200`) | `qwen3_plus_butterfly_res` (`8xH200`) |
|---|---:|---:|
| Non-embedding parameters | `22,820,099 (22.82M)` | **`22,784,256 (22.78M)`** (`-35.8K`) |
| Total parameters | `154,154,243 (154.15M)` | **`154,118,400 (154.12M)`** |
| Clocked training time (`8xH200`) | `914.78 s` | `1,371.37 s` |
| Judge checks (`ok / causal / roundtrip / offsets`) | `true / 0.0 / true / true` | `true / 0.0 / true / true` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | `0.202411` *(H100 ref `0.203440`)* | **`0.185620`** (**`-0.016791`, `-8.30%`**) |
| `dev_bpb` / `dev_bpb_reply` / `dev_bpb_tool_call` | `0.195941` / `0.328007` / `0.177801` | **`0.180466`** / **`0.306875`** / **`0.163102`** |

## License

MIT License (`Copyright (c) 2026 SWE-PreTrain authors`, ButterflyRes `Copyright (c) 2026 yanghu819`).
