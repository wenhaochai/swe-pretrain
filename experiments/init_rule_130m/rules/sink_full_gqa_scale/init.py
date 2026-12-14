import math
import torch


def init_weights(model, cfg, seed):
    """Scale MuonH-pinned full-attention sink_proj weights by sqrt((heads + kv_heads) / (2 * kv_heads))."""
    del seed
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    scale = math.sqrt(float(heads + kv_heads) / float(kv_heads + kv_heads))
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and role["kind"] == "sink" and role.get("layer_kind") == "full":
                param.mul_(scale)
