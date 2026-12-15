"""Read predecessor keys in a differential channel, rejecting shared dynamic taps."""
import torch


def init_weights(model, cfg, seed):
    for b in model.layers:
        if b.is_sliding:
            b.post_attn_scale.fill_(cfg['mlp_out_scale_init'])
            continue
        k = b.k_proj.weight.view(b.KV, b.hd, -1)
        q = b.q_proj.weight.view(b.KV, -1, b.hd, k.size(-1))[:, 0]
        a = k[:, ::2] + k[:, 1::2]
        pair = a.repeat_interleave(2, dim=1)
        pair.mul_(k.norm(dim=(1, 2), keepdim=True) / pair.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12))
        k.copy_(pair)
        sign = 1 - 2 * (torch.arange(b.hd) % 2)
        q.copy_(pair * sign[:, None] * (q.norm(dim=(1, 2), keepdim=True) / k.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)))
        b.k_sconv_static[1].view(b.KV, b.hd).copy_(sign)
