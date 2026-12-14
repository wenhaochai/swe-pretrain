import math
import torch


def init_weights(model, cfg, seed) -> None:
    """Quadratic SwiGLU input-norm parity on post_attention_layernorm."""
    del seed
    gamma = math.sqrt(float(cfg["attn_out_scale_init"]) / float(cfg["mlp_out_scale_init"]))
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".post_attention_layernorm") and roles[name]["kind"] == "gain":
                param.mul_(gamma)
