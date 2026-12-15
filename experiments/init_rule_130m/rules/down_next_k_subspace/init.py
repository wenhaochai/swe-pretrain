import torch


def init_weights(model, cfg, seed):
    """Equal-norm GQA next-layer key-subspace K-composition tilt on MLP down_proj.

    In Grouped-Query Attention (kv_heads * head_dim < hidden across all 4 ladder
    sizes: 1/4 of R^D at 130m, 520m, 1_2b and 1/3 at 300m), next-layer key
    projection W_k^{(l+1)} reads only fraction f = kv_heads * head_dim / D of R^D,
    stranding 1 - f (67%-75%) of layer-l SwiGLU MLP down_proj write energy in
    ker(W_k^{(l+1)}) while leaving post-qk_norm key directions dominated by the
    residual common mode.

    For each block layer l with a successor key matrix W_k^{(l+1)}, compute an
    orthonormal basis Q of rowspan(W_k^{(l+1)}) via reduced float64 QR (O(KV*hd)
    and O(I) gauge-invariant), blend W_down^{(l)} with its equal-Frobenius-norm
    orthogonal projection Q Q^T W_down^{(l)}, and restore the exact reference
    MuonH Frobenius norm ||W_down^{(l)}||_F. Closed-form geometry lifts MLP-to-key
    read energy from f to (1 + sqrt(f)) / 2 (25% -> 75% via 30.0 deg tilt at G=4;
    33.3% -> 78.9% via 27.4 deg tilt at G=3; exact identity at MHA f=1) while
    preserving full rank on ker(W_k^{(l+1)}) and leaving W_v^{(l+1)} overlap at f.
    """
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
            w_new = wd + (ref_norm / par_norm) * w_par
            new_norm = torch.linalg.vector_norm(w_new).clamp(min=eps)
            w_new.mul_(ref_norm / new_norm)
            w_down.copy_(w_new.to(dtype=w_down.dtype))
