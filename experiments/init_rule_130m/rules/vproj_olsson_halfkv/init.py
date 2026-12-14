import torch


def init_weights(model, cfg, seed):
    """Pre-full-attention (`L2 -> L3, L8 -> L9`) `50%`-KV `v_proj` `+45 deg` 2-layer Olsson `QK-OV` induction alignment.

    Aligns `g_lim = max(1, KV // 2)` (`50%` of KV groups: `1 / 2` at `130m`, `2 / 4` at `300m`, `520m`, and `1_2b`)
    of pre-full sliding layers' (`L2, L8` at `130m`/`300m`; `4` bridges at `520m`; `3` bridges at `1_2b`) `v_proj.weight`
    slices by `+45 deg` toward `U_g = (W_{k, g}^{(l+1)} O_{ns, g}^{(l)})^T Q_{ns, g}^{(l+1)}` (summed over non-selfmatch
    query heads `r >= 1` when `rep > 1`, commuting `0.0` ULP with `r = 0` `qk-selfmatch`), preserving the remaining `50%`
    of KV groups for local `1k` intra-block diversity and keeping exact `1.000000x` Frobenius norm (`0` norm diffs).
    """
    del seed
    eps = 10 ** -12
    roles = cfg["roles"]
    n_heads = int(cfg["heads"])
    n_kv = int(cfg["kv_heads"])
    hd = int(cfg["head_dim"])
    rep = n_heads // n_kv
    start_r = 1 if rep > 1 else 0
    g_lim = max(1, n_kv // 2)

    v_by_layer = {}
    o_by_layer = {}
    k_by_layer = {}
    q_by_layer = {}
    kind_by_layer = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and param.ndim == 2:
                li = role["layer"]
                if li is None:
                    continue
                kind_by_layer[li] = role["layer_kind"]
                if role["kind"] == "value":
                    v_by_layer[li] = param
                elif role["kind"] == "attn_out":
                    o_by_layer[li] = param
                elif role["kind"] == "key":
                    k_by_layer[li] = param
                elif role["kind"] == "query":
                    q_by_layer[li] = param

        for li, v_param in sorted(v_by_layer.items()):
            nxt = li + 1
            if kind_by_layer.get(nxt) != "full":
                continue
            o_param = o_by_layer.get(li)
            k_next = k_by_layer.get(nxt)
            q_next = q_by_layer.get(nxt)
            if o_param is None or k_next is None or q_next is None:
                continue
            d_model = int(v_param.shape[1])
            wv_orig = v_param.to(dtype=torch.float64)
            orig_norm = torch.linalg.vector_norm(wv_orig)
            wv = wv_orig.clone().view(n_kv, hd, d_model)
            wo = o_param.to(dtype=torch.float64).view(d_model, n_kv, rep, hd)
            wk_next = k_next.to(dtype=torch.float64).view(n_kv, hd, d_model)
            wq_next = q_next.to(dtype=torch.float64).view(n_kv, rep, hd, d_model)
            for g in range(g_lim):
                vg = wv[g]
                v_norm = torch.linalg.vector_norm(vg).clamp(min=eps)
                o_ns = wo[:, g, start_r:, :].sum(dim=1)
                q_ns = wq_next[g, start_r:, :, :].sum(dim=0)
                m_mat = wk_next[g] @ o_ns
                u_target = m_mat.mT @ q_ns
                u_norm = torch.linalg.vector_norm(u_target).clamp(min=eps)
                blended = vg + u_target * (v_norm / u_norm)
                b_norm = torch.linalg.vector_norm(blended).clamp(min=eps)
                wv[g] = blended * (v_norm / b_norm)
            wv_flat = wv.reshape(n_kv * hd, d_model)
            wv_flat.mul_(orig_norm / torch.linalg.vector_norm(wv_flat).clamp(min=eps))
            v_param.copy_(wv_flat.to(dtype=v_param.dtype))
