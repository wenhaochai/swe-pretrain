import math


def init_weights(model, cfg, seed):
    """DS-Init (Zhang, Titov & Sennrich, EMNLP 2019, arXiv:1908.11365; kexue.fm 8620, 9009):
    scale each layer-l attention output projection o_proj.weight by 1 / sqrt(l + 1).
    """
    params = dict(model.named_parameters())
    roles = cfg["roles"]
    for name in cfg["params"]:
        role = roles[name]
        if role["kind"] == "attn_out":
            layer_idx = int(role["layer"])
            if layer_idx > 0:
                params[name].mul_(1.0 / math.sqrt(layer_idx + 1.0))
