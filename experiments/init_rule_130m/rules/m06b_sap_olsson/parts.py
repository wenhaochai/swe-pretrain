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
- `olsson`: init-02/exp06-vproj-olsson-qk-halfkv (300m job 36, 0.14363): v_proj of each sliding layer before a full
  layer, half of the KV groups blended toward the 2-layer induction target built from o_proj (r >= 1), next-layer k_proj
  and next-layer q_proj (r >= 1); norms kept. Strength s is the weight of the target in the blend (1.0 = 45 deg).
- `upg`: init-07/exp07-up-gate-signbal (300m job 54, 0.14359): each up_proj row rotated to 45 deg from its gate_proj
  row, with signs chosen to cancel the summed down_proj columns; row norms kept. Strength is the weight of the gate
  direction (1.0 = 45 deg). Reads gate_proj and down_proj; `dnk` writes down_proj.
- `dnk`: init-01/exp06-down-next-k-subspace (300m job 59, 0.14414): each down_proj blended with its equal-norm
  projection onto the next layer's k_proj row space; norm kept. Strength s is the weight of the projection (1.0 =
  source). A recipe with both lists `upg` before `dnk`, so `upg` reads the reference down_proj and the bundle is the
  bit-exact union (`dnk` first changes 11 of 12 up_proj at 300m).
All parts act on disjoint tensors. `olsson` reads q_proj, which `qk` writes (r = 0 only, then a whole-tensor norm
rescale), so a recipe lists `olsson` before `qk`; every other read is of tensors no part writes. No random numbers.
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


def olsson(model, cfg, seed, s=1.0):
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
                blended = vg + s * u_target * (v_norm / u_norm)
                b_norm = torch.linalg.vector_norm(blended).clamp(min=eps)
                wv[g] = blended * (v_norm / b_norm)
            wv_flat = wv.reshape(n_kv * hd, d_model)
            wv_flat.mul_(orig_norm / torch.linalg.vector_norm(wv_flat).clamp(min=eps))
            v_param.copy_(wv_flat.to(dtype=v_param.dtype))


def upg(model, cfg, seed, strength=1.0):
    del seed
    roles = cfg["roles"]
    params = dict(model.named_parameters())
    d0 = int()
    d1 = int(bool(cfg))
    n_chunks = int(cfg["heads"]) + int(cfg["heads"])
    n_sweeps = int(cfg["layers"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles.get(name)
            if info is None or info.get("kind") != "mlp_up":
                continue
            prefix = name.rsplit("up_proj.weight", d1)[d0]
            wg = params[prefix + "gate_proj.weight"]
            wd = params[prefix + "down_proj.weight"]
            u = param.double()
            g = wg.double()
            r_tot = torch.linalg.norm(u)
            nu = torch.linalg.norm(u, dim=d1, keepdim=True)
            ng = torch.linalg.norm(g, dim=d1, keepdim=True)
            g_hat = g / ng
            u_perp = u - (u * g_hat).sum(dim=d1, keepdim=True) * g_hat
            u_perp = u_perp * (nu / torch.linalg.norm(u_perp, dim=d1, keepdim=True))
            w_eff = (wd.double() * (nu.squeeze(d1) * ng.squeeze(d1)).unsqueeze(d0)).float()
            dots = (u * g).sum(dim=d1).float()
            zero = dots.new_zeros(())
            ones = torch.ones_like(dots)
            s = torch.where(dots >= zero, ones, -ones)
            r_vec = (w_eff @ s).clone()
            r_n2 = torch.dot(r_vec, r_vec)
            col_norm2 = (w_eff * w_eff).sum(dim=d0)
            n_cols = int(w_eff.shape[d1])
            for _ in range(n_sweeps):
                flipped = False
                for c_idx in range(n_chunks):
                    sl = slice(c_idx, n_cols, n_chunks)
                    wc = w_eff[:, sl]
                    sc = s[sl]
                    gain = sc * (r_vec @ wc) - col_norm2[sl]
                    mask = gain > zero
                    if bool(mask.any()):
                        step = (sc + sc) * mask.to(dtype=sc.dtype)
                        r_try = r_vec - wc @ step
                        n2_try = torch.dot(r_try, r_try)
                        if bool(n2_try < r_n2):
                            r_vec = r_try
                            r_n2 = n2_try
                            s[sl] = torch.where(mask, -sc, sc)
                        else:
                            best = torch.argmax(gain)
                            sb = sc[best]
                            r_vec = r_vec - (sb + sb) * wc[:, best]
                            r_n2 = torch.dot(r_vec, r_vec)
                            sc_new = sc.clone()
                            sc_new[best] = -sb
                            s[sl] = sc_new
                        flipped = True
                if not flipped:
                    break
            s_col = s.double().unsqueeze(d1)
            u_new = u_perp + strength * (s_col * nu) * g_hat
            u_new = u_new * (nu / torch.linalg.norm(u_new, dim=d1, keepdim=True))
            u_new.mul_(r_tot / torch.linalg.norm(u_new))
            param.copy_(u_new.to(dtype=param.dtype))


def dnk(model, cfg, seed, s=1.0):
    del seed
    eps = torch.finfo(torch.float64).tiny
    roles = cfg["roles"]
    downs = {}
    keys = {}
    for name, param in model.named_parameters():
        info = roles[name]
        li = info["layer"]
        if info["group"] == "muonh" and li is not None:
            if info["kind"] == "mlp_out":
                downs[li] = param
            elif info["kind"] == "key":
                keys[li] = param
    if not downs or not keys:
        return
    with torch.no_grad():
        for li in sorted(downs):
            next_li = li + 1
            if next_li not in keys:
                continue
            w_down = downs[li]
            wd = w_down.double()
            ref_norm = torch.linalg.vector_norm(wd)
            if ref_norm <= eps:
                continue
            wk_t = keys[next_li].double().mT
            if wk_t.shape[1] >= wk_t.shape[0]:
                continue
            q_basis, _ = torch.linalg.qr(wk_t, mode="reduced")
            w_par = q_basis @ (q_basis.mT @ wd)
            par_norm = torch.linalg.vector_norm(w_par).clamp(min=eps)
            w_new = wd + s * (ref_norm / par_norm) * w_par
            new_norm = torch.linalg.vector_norm(w_new).clamp(min=eps)
            w_new.mul_(ref_norm / new_norm)
            w_down.copy_(w_new.to(dtype=w_down.dtype))


PARTS = {"post_mlp": post_mlp, "qk": qk, "ov": ov, "dyn": dyn, "sap": sap, "olsson": olsson, "upg": upg, "dnk": dnk}


def apply(model, cfg, seed, recipe):
    """recipe: sequence of (part name, strength)."""
    for name, s in recipe:
        PARTS[name](model, cfg, seed, s)
