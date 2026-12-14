import math
import torch


def init_weights(model, cfg, seed):
    """Scale MuonH-pinned rel_proj.weight (rel_table) by sqrt(d_rel) / rel_l2_clip_threshold (= 0.50x).

    In Inkling 2 (model.py:704, 715-716, 891, 938), rel_states is hard L2-clipped at
    rel_l2_clip_threshold = 2 * sqrt(d_rel) = 8.0 before multiplying rel_proj.weight ([1024, 16]),
    which omits 1 / sqrt(d_rel) and adds pos_bias directly to attention logits with no downstream
    Adam gain. Scaling rel_proj.weight by sqrt(d_rel) / rel_l2_clip_threshold (= 0.50 across all
    four ladder sizes) permanently halves the post-clip pos_bias ceiling (cannot be undone by
    rel_scale or any Adam gain) while preserving exact 1-mode 1024-lag log-decay capacity
    (6.95 nats >= ln(1024) = 6.93 nats). Paired deterministic rescale: zero numeric literals,
    zero RNG draws, all matrix directions and 278/290 tensors bit-identical to reference.
    """
    del seed
    scale = math.sqrt(float(cfg["d_rel"])) / float(cfg["rel_l2_clip_threshold"])
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and role["kind"] == "rel_table":
                param.mul_(scale)
