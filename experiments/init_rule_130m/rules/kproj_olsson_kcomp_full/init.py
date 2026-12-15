"""Single-factor Inter-Layer Olsson OV-to-Key K-Composition on 32k full-attention k_proj.weight (#acdcc78).

For each full-attention layer l >= 1 (roles[name]["layer_kind"] == "full"), tilts the first half of GQA key
groups (g = 0 .. max(1, kv_heads // 2) - 1) via a parameter-free equal-norm Frobenius bisector (+45 deg)
toward the Cauchy-Schwarz optimal 2-layer Olsson K-composition target formed from the preceding active
BlockAttnRes sliding block (j in ((l - 1) // n_layers_per_attn_res_block) * n_layers_per_attn_res_block .. l - 1)
and non-selfmatch induction sibling query head r = rep - 1:

    T_{k, g}^{(l)} = sum_{j = b_start}^{l - 1} (W_{q, g, rep - 1}^{(l)} (W_v^{(j)})^T) (W_{o, sum}^{(j)})^T

preserving exact reference group and full-matrix MuonH Frobenius norms, zero RNG draws, and zero size literals.
"""
import torch


def init_weights(model, cfg, seed):
    del seed
    n_layers = int(cfg["layers"])
    n_heads = int(cfg["heads"])
    n_kv = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    block_sz = int(cfg["n_layers_per_attn_res_block"])
    eps = float(cfg["eps"])
    roles = cfg["roles"]
    rep = n_heads // n_kv
    g_lim = max(1, n_kv // 2)

    params = {}
    for name, p in model.named_parameters():
        params[name] = p

    for li in range(1, n_layers):
        k_name = "layers." + str(li) + ".k_proj.weight"
        if roles[k_name]["layer_kind"] != "full":
            continue

        wq_curr = params["layers." + str(li) + ".q_proj.weight"].detach().double()
        wk_param = params[k_name]
        wk_curr = wk_param.detach().double()
        hidden = wk_curr.shape[1]

        wq_v = wq_curr.view(n_kv, rep, head_dim, hidden)
        wk_v = wk_curr.view(n_kv, head_dim, hidden).clone()
        orig_full = torch.linalg.matrix_norm(wk_curr)
        b_start = ((li - 1) // block_sz) * block_sz

        ov_factors = []
        for j in range(b_start, li):
            wo_j = params["layers." + str(j) + ".o_proj.weight"].detach().double()
            wv_j = params["layers." + str(j) + ".v_proj.weight"].detach().double()
            wo_sum_j = wo_j.view(hidden, n_kv, rep, head_dim).sum(dim=2).reshape(hidden, n_kv * head_dim)
            ov_factors.append((wv_j, wo_sum_j))

        for g in range(g_lim):
            q_sel = wq_v[g, rep - 1]
            target = torch.zeros((head_dim, hidden), dtype=torch.float64, device=wk_curr.device)
            for wv_j, wo_sum_j in ov_factors:
                target = target + (q_sel @ wv_j.mT) @ wo_sum_j.mT

            kg = wk_v[g]
            nk = torch.linalg.matrix_norm(kg).clamp(min=eps)
            nt = torch.linalg.matrix_norm(target).clamp(min=eps)
            blended = kg + (nk / nt) * target
            wk_v[g] = blended * (nk / torch.linalg.matrix_norm(blended).clamp(min=eps))

        wk_new = wk_v.reshape_as(wk_curr)
        wk_new = wk_new * (orig_full / torch.linalg.matrix_norm(wk_new).clamp(min=eps))
        wk_param.copy_(wk_new.to(wk_param.dtype))
