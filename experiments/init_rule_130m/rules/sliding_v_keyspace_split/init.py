"""Split sliding V row energy equally between its key space and its complement."""
import torch


def init_weights(model, cfg, seed):
    shape = (cfg['kv_heads'], cfg['head_dim'], cfg['hidden'])
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        k = layer.k_proj.weight.view(shape).double()
        v = layer.v_proj.weight.view(shape).double()
        basis = torch.linalg.qr(k.transpose(1, 2), mode='reduced').Q
        parallel = (v @ basis) @ basis.transpose(1, 2)
        perp = v - parallel
        balanced = parallel / parallel.norm(dim=2, keepdim=True) + perp / perp.norm(dim=2, keepdim=True)
        balanced.mul_(v.norm(dim=2, keepdim=True) / balanced.norm(dim=2, keepdim=True))
        layer.v_proj.weight.copy_(balanced.flatten(0, 1))
