# Init experiments on the Qwen3 130m baseline

This folder holds the code behind the Qwen3 rows of the run record on the experiment page
[Init Rules for SWE-PreTrain](https://wenhaochai.com/exps/swe-pretrain-init.html).
Every run trains the Qwen3 130m baseline for 4,959 steps with MuonH and AdamH and scores Dev AgenticBPB at the end.
Each folder is the full code of one run setting, as it ran; internal notes were trimmed from two comments of `nanotb_common.py`.

| Path | What changes against `base/` | Init seeds | Mean Dev AgenticBPB |
|---|---|---:|---:|
| `base/` | Nothing: the attention-output gain (`post_attention_layernorm`) starts at 1.0 | 1 to 6 | 0.20408 |
| `gain_0.25/` | The attention-output gain starts at 0.25 (`POST_ATTN_INIT` in `train.py`) | 1 to 6 | 0.19949 |
| `gain_0.5/` | It starts at 0.5 | 1 to 6 | 0.20303 |
| `gain_2.0/` | It starts at 2.0 | 1 to 6 | 0.20552 |
| `mlp_gain_0.25/` | The MLP-output gain (`post_mlp_layernorm`) starts at 0.25 | 1 to 6 | 0.20597 |
| `mlp_gain_2.0/` | It starts at 2.0 | 1 to 6 | 0.20344 |
| `rules/kaiming_normal/` | `init_rule.py` applies Kaiming normal after the reference draw | 1, 2, 3 | 0.20341 |
| `rules/xavier_normal/` | Xavier normal | 1, 2, 3 | 0.20261 |
| `rules/pytorch_default/` | PyTorch's default `nn.Linear` init | 1, 2, 3 | 0.20276 |
| `rules/mimetic/` | Mimetic init of the attention matrices | 1, 2, 3 | 0.20250 |
| `rules/orthogonal/` | Orthogonal init of every matrix | 1, 2, 3 | 0.20239 |
| `gain_profile/` | Each layer's attention-output gain starts at its trained value (0.60 to 2.13) | 1 to 6 | 0.20330 |
| `gain_1.0_lr4/` | The attention-output gain starts at 1.0 and its learning rate is x4 | 1 to 6 | 0.20162 |
| `gain_0.25_lr0.25/` | The attention-output gain starts at 0.25 and its learning rate is x1/4 | 1 to 6 | 0.20122 |
| `prenorm_scale_1.0/` | Pre-norm only (no output norms), a trainable attention-write scale that starts at 1.0 | 1 to 6 | 0.20526 |
| `prenorm_scale_0.25/` | The same, the scale starts at 0.25 | 1 to 6 | 0.20127 |
| `gain_0.25_mlp_0.25/` | Both output gains start at 0.25 | 1 to 6 | 0.20356 |
| `gain_0.5_mlp_2.0/` | Attention-output gain starts at 0.5 and MLP-output gain at 2.0 (ratio 1 : 4) | 1 to 6 | in progress |
| `gain_1.0_mlp_4.0/` | Attention-output gain starts at 1.0 and MLP-output gain at 4.0 (ratio 1 : 4) | 1 to 6 | in progress |
| `gain_0.125_mlp_0.5/` | Attention-output gain starts at 0.125 and MLP-output gain at 0.5 (ratio 1 : 4) | 1 to 6 | in progress |
| `gain_2.0_mlp_2.0/` | Both output gains start at 2.0 | 1 to 6 | in progress |
| `gain_0.25_frozen/` | The attention-output gain is fixed at 0.25 (learning rate 0) | 1 to 6 | in progress |
| `gain_1.0_frozen/` | The attention-output gain is fixed at 1.0 (learning rate 0) | 1 to 6 | in progress |
| `depth_24/gain_1.0/` | 24 layers instead of 6; the reference of the 24-layer rows | 1, 2, 3 | in progress |
| `depth_24/gain_0.5/` | 24 layers, the attention-output gain starts at 0.5 | 1, 2, 3 | in progress |
| `depth_24/gain_0.25/` | 24 layers, it starts at 0.25 | 1, 2, 3 | in progress |
| `depth_24/gain_0.125/` | 24 layers, it starts at 0.125 | 1, 2, 3 | in progress |
| `rules/orthogonal_pa0.25/` | Orthogonal, and the attention-output gain starts at 0.25 | 1, 2, 3 | 0.19893 |
| `rules/xavier_normal_pa0.25/` | Xavier normal, and the attention-output gain starts at 0.25 | 1, 2, 3 | 0.19937 |

Run (8 GPUs): `torchrun --standalone --nproc_per_node=8 train.py --data <dir with train/ and dev/ token splits> --seed <init seed>` from one folder.

## Long runs

`long_run/` trains the same Qwen3 baseline for one epoch over the train split and the 20 extra subsets
(64.6B tokens at 130m) and scores Dev AgenticBPB at every tenth of the epoch.
It is the published ladder trainer with one change: `INIT_POST_ATTN` sets the start value of the attention-output gain
(1.0, the default, is the published recipe). `--seed` sets both the init draw and the data order, so two runs with the
same seed see the same batches.

| Size | Start | Seed | Dev AgenticBPB at the end |
|---|---:|---:|---:|
| 130m | 0.25 | 1 | 0.17140 |

Run (8 GPUs, resumable; repeat the command until it exits 0):

```bash
INIT_POST_ATTN=0.25 python long_run/run_ot.py --size 130m --run <run dir> --curve <run dir>/curve.jsonl \
    --dev_sessions <data>/dev/sessions.jsonl.gz -- --seed 1 --data <data> --extra <extra subsets>
```

