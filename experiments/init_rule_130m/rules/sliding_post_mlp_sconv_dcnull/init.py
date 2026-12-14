import math
import torch


def init_weights(model, cfg, seed):
    """Exact DC-null, white-noise unit-variance causal filter on sliding-layer post_mlp_sconv."""
    del seed
    roles = cfg["roles"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            role = roles.get(name)
            if role is None:
                continue
            if role.get("kind") != "sconv_taps" or role.get("layer_kind") != "sliding":
                continue
            if not name.endswith(".post_mlp_sconv") or p.shape[0] <= 1:
                continue
            k = float(p.shape[0])
            lead = math.sqrt((k * k - 1.0) / k)
            p[0].add_(lead - 1.0)
            p[1:].sub_(lead / (k - 1.0))
