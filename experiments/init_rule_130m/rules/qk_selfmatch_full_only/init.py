"""q-k self-match (init-03 job 43, `init-03/exp04-gqa-qk-selfmatch@d17636a`) on full layers only.

Everything else is job 43 verbatim: query head r = 0 of each GQA KV group is blended +45 deg toward its key, each head's
norm and the matrix norm are kept, and no random numbers are drawn. The sliding layers keep their reference `q_proj`.
A which-tensors ablation of qk (init-25), at 300m.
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
        if kind == "query" and layer is not None and info.get("layer_kind") == "full":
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
