"""GQA-aligned -45-degree out_gate <-> -value novelty/anti-echo gate at exact 1.0000x Frobenius norm.

In frozen Inkling 2 Mini (model.py:709-710, 955-957):
  vs = v.float().repeat_interleave(rep, dim=1)
  gate = torch.sigmoid(F.linear(q_in, wo_gate))
  gated = attn_out.reshape(N, -1) * gate
Every query head h = g * rep + r in KV group g shares value slice W_{v,g} ([hd, D]), while its
post-attention sigmoid gate slice W_{ogate,(g,r)} ([hd, D], role['kind'] == 'out_gate',
role['group'] == 'muonh', follows == ['sigmoid_gate']) starts orthogonal to W_{v,g} (cos ~ 0).
Rotating each W_{ogate,(g,r)} by -45 deg toward -W_{v,g} via equal-norm subtraction at exact
per-head and full-matrix reference Frobenius norm (0 norm changes, 0 RNG draws, 0 tuning literals)
aligns gate channel i with the negative of value feature channel i: novel context features absent
at the query token (v_{g,i}(s) > 0, w_{v,g,i}^T q_in(t) < 0) gate open (> 0.5), while redundant
positive self-echo at s = t is damped without collapsing GQA inter-head rank.
"""
import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    params = dict(model.named_parameters())
    h_num = int(cfg["heads"])
    kv_num = int(cfg["kv_heads"])
    h_dim = int(cfg["head_dim"])
    d_hid = int(cfg["hidden"])
    rep = h_num // kv_num
    eps = 1e-12

    v_by_layer = {}
    ogate_by_layer = {}
    for name, role in roles.items():
        if role.get("group") != "muonh":
            continue
        kind = role.get("kind")
        layer = role.get("layer")
        if kind == "value":
            v_by_layer[layer] = params[name]
        elif kind == "out_gate":
            ogate_by_layer[layer] = params[name]

    with torch.no_grad():
        for layer, wog_p in ogate_by_layer.items():
            wv_p = v_by_layer[layer]
            wog_d = wog_p.detach().double()
            wv_d = wv_p.detach().double().reshape(kv_num, 1, h_dim, d_hid)
            orig_norm = torch.linalg.norm(wog_d)
            wog_v = wog_d.reshape(kv_num, rep, h_dim, d_hid)
            ogr_n = torch.linalg.norm(wog_v, dim=(-2, -1), keepdim=True).clamp(min=eps)
            vg_n = torch.linalg.norm(wv_d, dim=(-2, -1), keepdim=True).clamp(min=eps)
            blended = wog_v - (ogr_n / vg_n) * wv_d
            blended_n = torch.linalg.norm(blended, dim=(-2, -1), keepdim=True).clamp(min=eps)
            wog_new = (blended * (ogr_n / blended_n)).reshape(h_num * h_dim, d_hid)
            wog_new = wog_new * (orig_norm / torch.linalg.norm(wog_new).clamp(min=eps))
            wog_p.copy_(wog_new.to(dtype=wog_p.dtype))
