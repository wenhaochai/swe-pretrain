"""Round combo: init-10 job 24 (embed x 0.5*sqrt(D)) + init-03 job 43 (GQA 1-head-per-KV Q-K self-match).

The two parts touch disjoint tensors (embed.weight; the 12 query matrices). The Q-K part reads k_proj, which the
embed part does not touch, so the result is bit-identical to applying either part alone on its own tensors.
"""
import math

import torch


def _embed_rescale_05(model, cfg):
    # init-10/embed-rescale-05 (job 24, w9704), verbatim rule.
    P = dict(model.named_parameters())
    D = cfg["hidden"]
    P["embed.weight"].mul_(0.5 * math.sqrt(D))


def _qk_selfmatch(model, cfg):
    # init-03/exp04-gqa-qk-selfmatch (job 43, w9730, init.py 93c41489), body verbatim.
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


def init_weights(model, cfg, seed):
    del seed
    with torch.no_grad():
        _embed_rescale_05(model, cfg)
        _qk_selfmatch(model, cfg)
