import torch


def init_weights(model, cfg, seed):
    """Full-attention `BlockAttnRes`-boundary `o_proj` `+45 deg` `+V_proj^T` copy-subspace alignment at `1.000000x` norm.

    Across all 4 ladder sizes (`130m`, `300m`, `520m`, `1_2b`), `full_attn_every = 6`, `full_attn_offset = 3`, and
    `n_layers_per_attn_res_block = 3` (`model.py:147, 157-158, 1035-1038`), so every 32k `full`-attention layer
    (`role["layer_kind"] == "full"` — the sole layers without the 1,024-token sliding-window mask) is simultaneously a
    `BlockAttnRes` block boundary (`residual = a_f32`, replacing `block_residual` without an additive skip connection,
    `model.py:1172-1178`).

    On each `full`-attention layer, for `n_copy_h = max(1, rep // 2)` query heads per KV group (`2/4` at `130m`,
    `520m`, `1_2b`; `1/3` at `300m`), rotate the head's `o_proj.weight` slice `W_{o,(g, r)}^T` (`[hd, D]`) by `+45 deg`
    toward `+W_{v, g}` (`[hd, D]`) via equal-norm addition, preserving each head slice's Frobenius norm and rescaling
    the full `o_proj.weight` matrix in float64 back to its exact reference `||W_o||_F` (`0` RNG draws, `0` polar SVD
    spectrum distortion, `0` MuonH pinned-norm changes, leaving `rep - n_copy_h` heads per KV group untouched).
    """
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
                    blended = oh_t + vg * (o_norm / v_norm)
                    b_norm = torch.linalg.vector_norm(blended).clamp(min=eps)
                    wo[:, g, r_i, :] = (blended * (o_norm / b_norm)).mT
            wo_flat = wo.reshape(d_model, n_heads * hd)
            wo_flat.mul_(orig_norm / torch.linalg.vector_norm(wo_flat).clamp(min=eps))
            o_param.copy_(wo_flat.to(dtype=o_param.dtype))
