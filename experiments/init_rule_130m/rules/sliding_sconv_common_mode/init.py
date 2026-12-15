"""Sliding-layer causal common-mode subtraction on post_attn_sconv.

Inkling 2 applies a 4-tap causal depthwise convolution ``static_sconv`` after
attention output gating:

    y_t = (x_t + sum_{j=0}^{k-1} w_j * x_{t-j}) / sqrt(k + 1)

At reference initialization (w ~ N(0, 0.02^2)), sliding attention averages
nearly uniformly over the local window, driving attention-branch common-mode
fraction (aCMF) from 0.075 to 0.683 and final-hidden CMF to 0.415 at 130m.

Subtracting 1/k from the causal past taps w[1:] on sliding layers shifts the
step-0 post-attention filter to:

    x_t - (1/k) * sum_{j=1}^{k-1} x_{t-j}
      = (1/k) * DC + ((k - 1)/k) * (x_t - mean_{j=1..k-1} x_{t-j})

which suppresses sliding attention rank collapse while retaining 1/k DC
throughput, preserving lag-0 and paired reference jitter, leaving full-attention
layers untouched for long-range retrieval, and touching zero MuonH matrices.
"""

import torch


def init_weights(model, cfg, seed):
    del seed
    roles = cfg["roles"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            role = roles.get(name, {})
            if (
                role.get("layer_kind") == "sliding"
                and role.get("kind") == "sconv_taps"
                and name.endswith(".post_attn_sconv")
                and p.shape[0] > 1
            ):
                p[1:].sub_(1.0 / float(p.shape[0]))
