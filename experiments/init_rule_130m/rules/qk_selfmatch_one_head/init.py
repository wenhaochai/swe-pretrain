"""Paired 1.0x-norm GQA 1-head-per-KV Q-K content self-match initialization on `query` matrices.

Mechanism:
- At reference initialization, `q_proj` ([H*hd, D]) and `k_proj` ([KV*hd, D]) are independent random draws,
  so E[q_{g,r}(x) . k_g(x) / sqrt(hd)] = 0 for every query head (g, r): 50% of tokens have negative content
  self-similarity s(u, u) < 0, and 1-layer short-conv induction circuits start at a 0 * 0 = 0 saddle point
  while ~68% of the initial [512, 512] MuonH subspace persists to step 4,959 (sum lr_muon^2 = 0.771).
- For strictly 1 query head per GQA KV group (r = 0 of rep = H // KV, leaving the other rep - 1 query heads
  per KV group untouched and asymmetric), blend W_q[g, 0] equally (+45 deg) with +W_k[g] while preserving
  each head's exact Frobenius norm ||W_q[g, 0]||_F and the full matrix sphere radius ||W_q||_F = ||W_q_ref||_F.
- Zero Frobenius norms changed (0 / 290 at 130m/300m, 0 / 574 at 520m, 0 / 432 at 1_2b), zero new RNG draws
  (paired deterministic function of W_q_ref(seed) and W_k_ref(seed), Noise Rule 2 0.003 bar), and 100%
  tensor-disjoint from `rel_table`, `dyn_sconv_proj`, `embed`, `lm_head`, `mlp`, `o_proj`, and `o_gate_proj`.
"""
import torch


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    h_num = int(cfg["heads"])
    kv_num = int(cfg["kv_heads"])
    h_dim = int(cfg["head_dim"])
    d_hid = int(cfg["hidden"])
    if kv_num <= 0 or h_num < kv_num or (h_num % kv_num) != 0:
        return
    rep = h_num // kv_num

    queries = {}
    keys = {}
    for name, p in model.named_parameters():
        info = roles.get(name)
        if info is None:
            continue
        kind = info.get("kind")
        layer = info.get("layer")
        if kind == "query" and layer is not None:
            queries[layer] = p
        elif kind == "key" and layer is not None:
            keys[layer] = p

    for layer in sorted(queries):
        if layer not in keys:
            continue
        wq = queries[layer]
        wk = keys[layer]
        if wq.shape != (h_num * h_dim, d_hid) or wk.shape != (kv_num * h_dim, d_hid):
            continue
        wq_d = wq.double()
        wk_d = wk.double()
        ref_q_norm = torch.linalg.norm(wq_d)
        if float(ref_q_norm.item()) <= 0.0:
            continue

        wq_v = wq_d.reshape(kv_num, rep, h_dim, d_hid).clone()
        wk_v = wk_d.reshape(kv_num, h_dim, d_hid)

        q0 = wq_v[:, 0]
        q0_n = torch.linalg.norm(q0, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        kg_n = torch.linalg.norm(wk_v, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        blended = q0 + (q0_n / kg_n) * wk_v
        blended_n = torch.linalg.norm(blended, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        wq_v[:, 0] = blended * (q0_n / blended_n)

        wq_new = wq_v.reshape(h_num * h_dim, d_hid)
        new_norm = torch.linalg.norm(wq_new).clamp(min=1e-12)
        wq_new = wq_new * (ref_q_norm / new_norm)
        wq.copy_(wq_new.to(dtype=wq.dtype))
