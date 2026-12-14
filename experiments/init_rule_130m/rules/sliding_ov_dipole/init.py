import torch


def init_weights(model, cfg, seed):
    del seed
    eps = 10 ** -12
    roles = cfg["roles"]
    n_heads = int(cfg["heads"])
    n_kv = int(cfg["kv_heads"])
    hd = int(cfg["head_dim"])
    rep = n_heads // n_kv
    if rep < 2:
        return

    v_by_layer = {}
    o_by_layer = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and param.ndim == 2 and role["layer_kind"] == "sliding":
                if role["kind"] == "value":
                    v_by_layer[role["layer"]] = param
                elif role["kind"] == "attn_out":
                    o_by_layer[role["layer"]] = param

        for layer_idx, wo_param in sorted(o_by_layer.items()):
            wv_param = v_by_layer.get(layer_idx)
            if wv_param is None:
                continue
            d_model = int(wo_param.shape[0])
            wo_orig = wo_param.to(dtype=torch.float64)
            orig_norm = torch.linalg.vector_norm(wo_orig)
            wo = wo_orig.clone().view(d_model, n_kv, rep, hd)
            wv = wv_param.to(dtype=torch.float64).view(n_kv, hd, d_model)
            vg_norm = torch.linalg.vector_norm(wv, dim=(-2, -1), keepdim=True).clamp(min=eps)

            o0_t = wo[:, :, 0, :].permute(1, 2, 0)
            o0_norm = torch.linalg.vector_norm(o0_t, dim=(-2, -1), keepdim=True).clamp(min=eps)
            b0 = o0_t + wv * (o0_norm / vg_norm)
            b0_norm = torch.linalg.vector_norm(b0, dim=(-2, -1), keepdim=True).clamp(min=eps)
            wo[:, :, 0, :] = (b0 * (o0_norm / b0_norm)).permute(2, 0, 1)

            o1_t = wo[:, :, 1, :].permute(1, 2, 0)
            o1_norm = torch.linalg.vector_norm(o1_t, dim=(-2, -1), keepdim=True).clamp(min=eps)
            b1 = o1_t - wv * (o1_norm / vg_norm)
            b1_norm = torch.linalg.vector_norm(b1, dim=(-2, -1), keepdim=True).clamp(min=eps)
            wo[:, :, 1, :] = (b1 * (o1_norm / b1_norm)).permute(2, 0, 1)

            wo_flat = wo.reshape(d_model, n_heads * hd)
            wo_flat.mul_(orig_norm / torch.linalg.vector_norm(wo_flat).clamp(min=eps))
            wo_param.copy_(wo_flat.to(dtype=wo_param.dtype))
