"""Embed-free merge parts (init-24). Each part is the scored single rule, copied verbatim, with one strength knob.

At strength 1.0 every part is bit-identical to its source rule (checked tensor by tensor against the source files):
- `post_mlp`: init-01/exp05-post-mlp-scale-parity (job 40, 0.16293): post_mlp_scale <- attn_out_scale_init.
  Strength s sets post_mlp_scale = ref * (attn_out_scale_init / ref) ** s (log scale; s = 0.5 gives the geometric
  mean sqrt(attn_out_scale_init * mlp_out_scale_init), the rule of init-25/pms-half, job 8).
- `qk`: init-03/exp04-gqa-qk-selfmatch (job 43, 0.16424): query head 0 of each KV group blended toward W_k[g], norms
  kept. Strength s is the weight of W_k in the blend (1.0 = 45 deg).
- `ov`: init-02/exp05-full-ov-copy (job 29, 0.16474): full-layer o_proj heads 0..rep//2-1 blended toward W_v[g]^T,
  norms kept. Strength s is the weight of W_v in the blend (1.0 = 45 deg).
- `dyn`: init-07/exp02-dyn-sconv-std (jobs 17 / 76): full-layer k/v_sconv_proj x sconv_init_std. Strength s gives the
  factor sconv_init_std ** s.
- `sap`: init-05/exp06-sliding-attn-scale-parity (130m job 54; 300m 0.14225): sliding-layer post_attn_scale <-
  mlp_out_scale_init. Strength s sets post_attn_scale = ref * (mlp_out_scale_init / ref) ** s (log scale).
All parts act on disjoint tensors and read only reference tensors that no other part writes, so the order does not
matter. No random numbers.
"""
import torch


def post_mlp(model, cfg, seed, s=1.0):
    del seed
    if not cfg.get("sublayer_scale"):
        return
    target = float(cfg["attn_out_scale_init"])
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        info = roles[name]
        if info["group"] == "adam" and info["kind"] == "adam_scalar" and info["ref_init"] == "mlp_out_scale_init":
            if s == 1.0:
                param.fill_(target)
            else:
                ref = float(cfg["mlp_out_scale_init"])
                param.fill_(ref * (target / ref) ** s)


def qk(model, cfg, seed, s=1.0):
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
        blended = q0 + s * (q0_n / kg_n) * wk_v
        blended_n = torch.linalg.norm(blended, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        wq_v[:, 0] = blended * (q0_n / blended_n)

        wq_new = wq_v.reshape(h_num * h_dim, d_hid)
        new_norm = torch.linalg.norm(wq_new).clamp(min=1e-12)
        wq_new = wq_new * (ref_q_norm / new_norm)
        wq.copy_(wq_new.to(dtype=wq.dtype))


def ov(model, cfg, seed, s=1.0):
    eps = 10 ** -12
    roles = cfg["roles"]
    n_heads = int(cfg["heads"])
    n_kv = int(cfg["kv_heads"])
    hd = int(cfg["head_dim"])
    rep = n_heads // n_kv
    n_copy_h = max(1, rep // 2)

    v_by_layer = {}
    o_by_layer = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and param.ndim == 2 and role["layer_kind"] == "full":
                if role["kind"] == "value":
                    v_by_layer[role["layer"]] = param
                elif role["kind"] == "attn_out":
                    o_by_layer[role["layer"]] = param

        for layer_idx, o_param in sorted(o_by_layer.items()):
            v_param = v_by_layer.get(layer_idx)
            if v_param is None:
                continue
            d_model = int(o_param.shape[0])
            wo_orig = o_param.to(dtype=torch.float64)
            orig_norm = torch.linalg.vector_norm(wo_orig)
            wo = wo_orig.clone().view(d_model, n_kv, rep, hd)
            wv = v_param.to(dtype=torch.float64).view(n_kv, hd, d_model)
            for g in range(n_kv):
                vg = wv[g]
                v_norm = torch.linalg.vector_norm(vg).clamp(min=eps)
                for r_i in range(n_copy_h):
                    oh_t = wo[:, g, r_i, :].mT
                    o_norm = torch.linalg.vector_norm(oh_t).clamp(min=eps)
                    blended = oh_t + s * vg * (o_norm / v_norm)
                    b_norm = torch.linalg.vector_norm(blended).clamp(min=eps)
                    wo[:, g, r_i, :] = (blended * (o_norm / b_norm)).mT
            wo_flat = wo.reshape(d_model, n_heads * hd)
            wo_flat.mul_(orig_norm / torch.linalg.vector_norm(wo_flat).clamp(min=eps))
            o_param.copy_(wo_flat.to(dtype=o_param.dtype))


def dyn(model, cfg, seed, s=1.0):
    sconv_std = float(cfg["sconv_init_std"]) ** s
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if roles[name]["kind"] == "dyn_sconv_proj":
                param.mul_(sconv_std)


def sap(model, cfg, seed, s=1.0):
    del seed
    roles = cfg["roles"]
    target = float(cfg["mlp_out_scale_init"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles.get(name)
            if (
                info is not None
                and info.get("kind") == "adam_scalar"
                and info.get("ref_init") == "attn_out_scale_init"
                and info.get("layer_kind") == "sliding"
            ):
                if s == 1.0:
                    param.fill_(target)
                else:
                    ref = float(cfg["attn_out_scale_init"])
                    param.fill_(ref * (target / ref) ** s)


PARTS = {"post_mlp": post_mlp, "qk": qk, "ov": ov, "dyn": dyn, "sap": sap}


def apply(model, cfg, seed, recipe):
    """recipe: sequence of (part name, strength)."""
    for name, s in recipe:
        PARTS[name](model, cfg, seed, s)
