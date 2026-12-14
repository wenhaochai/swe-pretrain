import math
import torch


def init_weights(model, cfg, seed):
    """Scale MuonH-pinned sliding-window k_proj weights by sqrt(head_dim) / qk_l2_clip_threshold (= 0.5x).

    Cancels the 2x post-clip query norm inflation (||q_clipped||_2 = qk_l2_clip_threshold = 2 * sqrt(head_dim))
    on local sliding-window layers while keeping full-attention (32k long-range copy) layers at reference 1.0x.
    Paired in-place rescaling: zero RNG consumption, zero direction edits, dynamic across all ladder sizes.
    """
    scale = math.sqrt(float(cfg["head_dim"])) / float(cfg["qk_l2_clip_threshold"])
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and role["kind"] == "key" and role["layer_kind"] == "sliding":
                param.mul_(scale)
