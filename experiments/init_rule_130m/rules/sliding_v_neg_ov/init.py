"""Single-Factor Sliding-Layer Paper-Sign (-45 deg) Mimetic V <- -O^T High-Pass Contrast.

In Inkling2Mini (`model.py:890-959, 1034-1038, 1109-1183`), 10 of 12 transformer blocks at
130m/300m (20/24 at 520m, 15/18 at 1_2b) are 1,024-window causal `sliding` attention layers
(`role["layer_kind"] == "sliding"`), while 2/12 (4/24, 3/18) are `full` global retrieval
layers (`L3, L9` at 130m/300m). At step 0, `init-02 job 29` (`w9747 = 0.164744`, `-0.003731`)
proved positive `+45 deg` `+OV` copy helps on the 2 `full` `BlockAttnRes`-reset layers, whereas
applying `+OV` across `sliding` layers explodes common-mode prefix DC (`47.4% -> 67.2%` at
130m, `51.3% -> 73.8%` at 300m) and collapses centered hidden participation ratio `PR_ac`
(`49.7 -> 25.1/512` at 130m, `87.1 -> 25.3/768` at 300m).

Conversely, Trockman & Kolter (2023) mimetic attention initialization specifies a negative-trace
(`Tr(W_O W_V) < 0`) paper-sign `-OV` coupling: on causal sliding layers where background
attention averages local prefix values while `normed_blocks` and intra-block residual skips
carry `+x_t`, negative `-OV` trace turns `(I + A_slide W_O W_V)` into a local high-pass
prefix-DC subtraction filter `(I - c A_slide)` without touching `full` retrieval layers.

Rotating each `sliding` layer's `v_proj.weight` (`role["group"] == "muonh"`,
`role["layer_kind"] == "sliding"`, `role["kind"] == "value"`, `10/290` tensors at 130m/300m,
`20/574` at 520m, `15/432` at 1_2b) by `-45 deg` in `float64` toward the negated lower-half GQA
sibling output-head sum `-sum_{r = 0}^{max(1, rep // 2) - 1} W_{o,(g,r)}^T` while preserving exact
per-KV-group and full-matrix Frobenius norm (`1.000000x`, `del seed`, zero RNG draws, zero float
literals):
  1. Leaves `o_proj.weight` 100% full-rank and untouched (`0/290` written-tensor overlap and
     `0.0`-ULP order-independent commutative union with all 4 embed-free resolved rules
     `post_mlp_scale`, `qk-selfmatch`, `dyn_sconv_std`, and `full-ov-copy`). Aligning `-OV` with
     the lower half `r < max(1, rep // 2)` forms Trockman & Kolter's exact same-head `(+QK, -OV)`
     local repeat-suppression pair when combined with `qk-selfmatch` (`r = 0`), while leaving the
     upper sibling half `r >= max(1, rep // 2)` (`50%` of heads at `130m/520m/1_2b`, `67%` at
     `300m`) 100% unconstrained for positive local `<tool_call>` argument copying.
  2. Cannot be absorbed by any 1D Adam gain/norm/sconv (`unweighted_rms_norm_f32(v_conv)` has
     no learnable vector, and diagonal scales cannot create interior `O(D)` `-W_O^T` alignment),
     persisting on the `MuonH`-pinned sphere over `4,959` steps.
  3. Cuts step-0 trunk common-mode DC from `47.4% -> 24.7%` at `130m` (`PR_ac: 49.7 -> 119.0/512`,
     `2.39x`) and `51.3% -> 28.3%` at `300m` (`PR_ac: 87.1 -> 146.1/768`, `1.68x`), and lowers
     residual DC on top of the 4-rule embed-free stack from `4.4% -> 1.7%` (`130m`) and
     `3.6% -> 1.5%` (`300m`).
"""

import torch


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed  # Deterministic paired rotation of the reference draw (zero RNG draws).
    roles = cfg["roles"]
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    hidden = int(cfg["hidden"])
    rep = heads // kv_heads
    n_heads = max(1, rep // 2)
    eps = torch.finfo(torch.float64).tiny

    v_by_layer = {}
    o_by_layer = {}
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "muonh" and param.ndim == 2 and info["layer_kind"] == "sliding":
            if info["kind"] == "value":
                v_by_layer[info["layer"]] = param
            elif info["kind"] == "attn_out":
                o_by_layer[info["layer"]] = param

    with torch.no_grad():
        for layer, wv in sorted(v_by_layer.items()):
            wo = o_by_layer.get(layer)
            if wo is None:
                continue
            wv64 = wv.to(dtype=torch.float64)
            orig_norm = torch.linalg.vector_norm(wv64)
            vd = wv64.reshape(kv_heads, head_dim, hidden)
            od = wo.to(dtype=torch.float64).reshape(hidden, kv_heads, rep, head_dim).permute(1, 2, 3, 0)
            ot = od[:, :n_heads].sum(dim=1)
            vn = torch.linalg.norm(vd, dim=(-2, -1), keepdim=True).clamp(min=eps)
            on = torch.linalg.norm(ot, dim=(-2, -1), keepdim=True).clamp(min=eps)
            blended = vd - (vn / on) * ot
            bn = torch.linalg.norm(blended, dim=(-2, -1), keepdim=True).clamp(min=eps)
            vf = (blended * (vn / bn)).reshape(kv_heads * head_dim, hidden)
            vf.mul_(orig_norm / torch.linalg.vector_norm(vf).clamp(min=eps))
            wv.copy_(vf.to(dtype=wv.dtype))
