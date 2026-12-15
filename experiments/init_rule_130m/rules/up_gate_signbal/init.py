import torch


def init_weights(model, cfg, seed):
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
            u_new = u_perp + (s_col * nu) * g_hat
            u_new = u_new * (nu / torch.linalg.norm(u_new, dim=d1, keepdim=True))
            u_new.mul_(r_tot / torch.linalg.norm(u_new))
            param.copy_(u_new.to(dtype=param.dtype))
