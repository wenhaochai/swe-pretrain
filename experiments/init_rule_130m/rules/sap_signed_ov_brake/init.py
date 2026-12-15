"""Set sliding attention gain signs to oppose the channelwise OV echo."""
import torch


def init_weights(model, cfg, seed):
    parity = cfg['mlp_out_scale_init']
    for layer in model.layers:
        if not layer.is_sliding:
            continue
        o = layer.o_proj.weight
        v = layer.v_proj.weight
        merged = o.reshape(o.size(0), layer.KV, -1, layer.hd).sum(dim=2)
        echo = (merged.flatten(1) * v.T).sum(dim=1)
        layer.post_attn_scale.copy_(torch.where(echo > 0, -parity, parity))
