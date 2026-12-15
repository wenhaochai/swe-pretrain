"""init-12/exp01-qproj-r1-priv-qk: DualSurface token-private QK disambiguation on GQA sibling head r=1.

For each layer's pinned MuonH query projection `q_proj.weight` (`role["kind"] == "query"`) and each KV group
`g in 0 .. kv_heads - 1`, rotates GQA sibling query head `r_idx = 1 if rep > 1 else 0` by +45 degrees in float64 toward
the token-private DualSurface first half `[:hidden // 2]` of `k_proj.weight[g]` (zeroing the shared lexical-surface
second half `[hidden // 2 :]`), preserving exact per-head Frobenius norm and full-matrix Frobenius norm (`1.000000x`)
while leaving all other sibling query heads (`r != r_idx`) and all other 278/290 tensors bit-identical.
"""
import torch


def init_weights(model, cfg, seed):
    del seed
    eps = 10 ** -12
    roles = cfg["roles"]
    h_num = int(cfg["heads"])
    kv_num = int(cfg["kv_heads"])
    h_dim = int(cfg["head_dim"])
    d_hid = int(cfg["hidden"])
    if kv_num <= 0 or h_num < kv_num or (h_num % kv_num) != 0:
        return
    rep = h_num // kv_num
    r_idx = 1 if rep > 1 else 0
    priv_dim = d_hid // 2
    if priv_dim <= 0:
        return

    queries = {}
    keys = {}
    for name, param in model.named_parameters():
        info = roles.get(name)
        if info is None:
            continue
        if info.get("group") != "muonh" or param.ndim != 2:
            continue
        kind = info.get("kind")
        layer = info.get("layer")
        if kind == "query" and layer is not None:
            queries[layer] = param
        elif kind == "key" and layer is not None:
            keys[layer] = param

    with torch.no_grad():
        for layer in sorted(queries):
            if layer not in keys:
                continue
            wq = queries[layer]
            wk = keys[layer]
            if wq.shape != (h_num * h_dim, d_hid) or wk.shape != (kv_num * h_dim, d_hid):
                continue

            wq_view = wq.view(kv_num, rep, h_dim, d_hid)
            wk_view = wk.view(kv_num, h_dim, d_hid)

            qr = wq_view[:, r_idx].to(dtype=torch.float64)
            kp = wk_view[..., :priv_dim].to(dtype=torch.float64)

            qr_n = torch.linalg.vector_norm(qr, dim=(-2, -1), keepdim=True).clamp(min=eps)
            kp_n = torch.linalg.vector_norm(kp, dim=(-2, -1), keepdim=True).clamp(min=eps)
            if bool((qr_n <= eps).any()) or bool((kp_n <= eps).any()):
                continue

            blended = qr.clone()
            blended[..., :priv_dim] = qr[..., :priv_dim] + (qr_n / kp_n) * kp
            blended_n = torch.linalg.vector_norm(blended, dim=(-2, -1), keepdim=True).clamp(min=eps)
            q_new = blended * (qr_n / blended_n)

            wq_view[:, r_idx].copy_(q_new.to(dtype=wq.dtype))
