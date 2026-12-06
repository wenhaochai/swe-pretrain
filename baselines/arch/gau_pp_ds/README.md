# `gau_pp_ds`: GAU++ with DualSurface Lexical Slice Sharing (`dual_surface = True`)

Identical to `baselines/arch/gau_pp` (`22.93M` non-embedding parameters, 6-layer multi-head hybrid GAU + SwiGLU) with `dual_surface = True`: during training, `embed` and `lm_head` compose each token vector from four channel slices (`[0:256]` token-private, `[256:384]` lowercase-stem representative, `[384:448]` digit-masked 3-byte prefix representative, `[448:512]` digit-masked 3-byte suffix representative) derived from the 128,256-token Llama 3 BPE vocabulary, then fold the composed slices into plain `embed` and `lm_head` matrices before evaluation and checkpoint saving (zero inference overhead).

## Run with the Public SWE-PreTrain Harness

```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/gau_pp_ds \
    --data ./swe_pretrain_data --out ./runs/gau_pp_ds
```

## Architecture Ablation Summary (`4,959` Steps, `16 x 32,768` Tokens/Step, `lr_mult = 1.0`)

| Metric / Property | Value |
|---|---|
| Non-embedding parameters | `22,927,103 (22.93M)` |
| Total parameters | `154,261,247 (154.26M, folded after training)` |
| Compute at 32K context | `0.730 GFLOPs/token (causal fwd+bwd at 32K)` |
| Planned steps (`--seed 0`) | `4959` (`2,599,944,192` tokens, `--time_schedule 0`) |
| Clocked training time (`8xH100 80GB`) | `844.83 s` |
| **Dev AgenticBPB (`dev_bpb_tool_args`)** | **`0.182232`** (`0.1822`) |

See [`PORT.md`](PORT.md) for upstream sources, authorship, scaling choices, and exact adaptation details.

## License

MIT License, Copyright (c) 2026 SWE-PreTrain authors.
