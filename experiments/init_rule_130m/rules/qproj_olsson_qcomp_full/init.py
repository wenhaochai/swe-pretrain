"""Full-layer GQA head r=rep-1 2-hop Olsson Q-Composition induction bridge.

In Inkling 2, every 32k full-attention boundary layer `fl` (`L3, L9` at 130m/300m;
`L3, L9, L15, L21` at 520m; `L3, L9, L15` at 1_2b) follows a BlockAttnRes chunk of
`B = n_layers_per_attn_res_block` sliding layers (`fl - B .. fl - 1`).

Across the preceding sliding chunk, the non-selfmatch (`r >= 1`) sliding attention
heads write predecessor-shifted features into the residual stream through the
summed OV map:

    OV_chunk = sum_{j in chunk(fl)} sum_{g' = 0}^{KV - 1} (sum_{r = 1}^{rep - 1} W_{o, g', r}^{(j)}) @ W_{v, g'}^{(j)}

which is 100% O(hd)-gauge-invariant on every internal sliding-head wire and never
reads GQA head `r = 0` (leaving `qk-selfmatch` / `qk-signcode` / `r = 0` self-echo
completely untouched and guaranteeing 0.0-ULP commutativity with `m05-sap-qk`).

For each KV group `g` at full layer `fl`, the contracted 4-matrix Olsson target

    T_g = W_{k, g}^{(fl)} @ OV_chunk   in R^{hd x D}

aligns query head `(g, r_last)` (`r_last = rep - 1`, private to `r_last` and
disjoint from `r = 0` and `r = 1`) so that `q_t^{(g, r_last)} . k_s^{(g)}` scores
`x_t^T (OV_chunk)^T W_{k, g}^T W_{k, g} x_s`, rewarding earlier successor tokens
whose predecessor matched the current query token.

Taking the semi-orthogonal polar factor `polar(T_g) = U V^T` removes the doubly
concentrated singular-value decay of the 3-matrix product (improving full-matrix
`W_q` conditioning across seeds), and forming the parameter-free equal-energy
midpoint (`q_unit + t_unit`, exact 45 deg) restores exact per-head and full-matrix
Frobenius norms (1.000000x) with zero float literals and zero RNG draws.
"""

import torch


def init_weights(model, cfg, seed):
    del seed
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    hidden = int(cfg["hidden"])
    rep = heads // kv_heads
    if rep < 2:
        return
    r_tgt = rep - 1
    kinds = cfg["kinds"]
    block_size = int(cfg["model_config"]["n_layers_per_attn_res_block"])
    roles = cfg["roles"]
    eps = torch.finfo(torch.float64).eps

    by_layer = {}
    for name, p in model.named_parameters():
        role = roles.get(name)
        if role is None:
            continue
        li = role.get("layer")
        kind = role.get("kind")
        if li is not None and kind in ("query", "key", "value", "attn_out"):
            by_layer.setdefault(int(li), {})[kind] = p

    with torch.no_grad():
        for fl, lkind in enumerate(kinds):
            if lkind != "full" or fl == 0:
                continue
            full_p = by_layer.get(fl, {})
            if "query" not in full_p or "key" not in full_p:
                continue

            chunk = [j for j in range(max(0, fl - block_size), fl) if kinds[j] == "sliding"]
            if not chunk:
                continue

            q_param = full_p["query"]
            wq0 = q_param.detach().to(torch.float64)
            orig_norm = wq0.norm()
            wq = wq0.clone().view(kv_heads, rep, head_dim, hidden)
            wk_flat = full_p["key"].detach().to(torch.float64)  # [KV * hd, D]

            # Associate from left: (W_k @ W_o) @ W_v avoids [D, D] allocation and is algebraically identical.
            targets_flat = torch.zeros_like(wk_flat)
            for j in chunk:
                sl_p = by_layer.get(j, {})
                if "value" not in sl_p or "attn_out" not in sl_p:
                    continue
                wo_j = sl_p["attn_out"].detach().to(torch.float64).view(hidden, kv_heads, rep, head_dim)
                wv_j = sl_p["value"].detach().to(torch.float64)  # [KV * hd, D]
                # Contract non-r0 heads (r >= 1) per KV group: O(hd)-gauge-invariant and 0-ULP disjoint from r=0.
                wo_sum = wo_j[:, :, 1:, :].sum(dim=2).reshape(hidden, kv_heads * head_dim)
                targets_flat.add_((wk_flat @ wo_sum) @ wv_j)

            targets = targets_flat.view(kv_heads, head_dim, hidden)
            for g in range(kv_heads):
                q_head = wq[g, r_tgt]
                q_norm = q_head.norm().clamp(min=eps)
                target = targets[g]
                gram = target @ target.mT
                evals, evecs = torch.linalg.eigh(gram)
                inv_sqrt = evals.clamp(min=eps).rsqrt()
                t_polar = (evecs * inv_sqrt) @ (evecs.mT @ target)
                q_unit = q_head / q_norm
                t_unit = t_polar / t_polar.norm().clamp(min=eps)
                blend = q_unit + t_unit
                wq[g, r_tgt] = blend * (q_norm / blend.norm().clamp(min=eps))

            flat = wq.reshape_as(wq0)
            flat.mul_(orig_norm / flat.norm().clamp(min=eps))
            q_param.copy_(flat.to(dtype=q_param.dtype))
