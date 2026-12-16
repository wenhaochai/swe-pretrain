"""Line 3 (Clocks): Copy-Before-Content & Local-Before-Global Clock Cascade.

Orders component learning times across Inkling 2 without changing any 2D matrix
norm, post_attn_scale, post_mlp_scale, q_scale, or step-0 sliding write RMS:

1. Local before global + early local before late local:
   For each local `sliding` layer l in {0, ..., L - 1} with normalized depth
   u_l = l / max(1, L - 1) and short-conv tap count K = cfg["sconv_kernel_size"],
   set the effective 4-tap filter radius
       alpha_l = (1 + u_l) / (1 + K)   in [1/(1+K), 2/(1+K)]  (= [0.20, 0.40] for K=4),
   while leaving global `full` 32K layers untouched on their slower NorMuonH
   rotational clock (and preserving full q_scale = 1.0).

2. Copy before content (local value-copy & predecessor-key taps + positional copy):
   - Projectively scale sliding `v_sconv` effective filter (1 + w_0, w_1, w_2, w_3)
     by alpha_l: downstream unweighted_rms_norm_f32 keeps step-0 values invariant
     while accelerating local 4-tap value-copy learning by 1/alpha_l (5.0x -> 2.5x).
   - Projectively scale sliding `k_sconv` effective filter (1 + w_0, w_1, w_2, w_3)
     by alpha_l: accelerates lag-1..3 predecessor-key induction tap learning by
     1/alpha_l (5.0x -> 2.5x) and quiets step-0 random content-logit variance by
     alpha_l^2 (25x -> 6.25x) until unconstrained Adam re-opens (1 + w_{k,0}).
   - Set sliding `rel_scale` to the exact step-0 logit-variance conservation value
         r_scale_l = sqrt(1 + (1 - alpha_l^2) / (1 + K)),
     handing step-0 local attention to relative-position copy offsets (99.3% -> 97.3%
     of score variance vs 83.3% in reference) while conserving total score variance,
     attention concentration, step-0 sliding write RMS, and common-mode fraction.
"""
import math
import torch


def init_weights(model, cfg, seed: int) -> None:
    del seed  # Deterministic transform of the seed-drawn reference initialization.
    n_layers = int(cfg["layers"])
    denom_depth = float(max(1, n_layers - 1))
    inv_one_plus_k = 1.0 / (1.0 + float(cfg["sconv_kernel_size"]))
    kinds = cfg["kinds"]

    with torch.no_grad():
        for idx, kind in enumerate(kinds):
            if kind != "sliding":
                continue
            blk = model.layers[idx]
            u = float(idx) / denom_depth
            alpha = (1.0 + u) * inv_one_plus_k

            # Projective 4-tap rescale of effective filter h = (1 + w_0, w_1, w_2, w_3).
            blk.v_sconv.mul_(alpha)
            blk.v_sconv[0].add_(alpha - 1.0)

            blk.k_sconv.mul_(alpha)
            blk.k_sconv[0].add_(alpha - 1.0)

            # Exact step-0 sliding attention score-variance conservation on rel_scale.
            rel_gain = math.sqrt(1.0 + (1.0 - alpha * alpha) * inv_one_plus_k)
            blk.rel_scale.fill_(rel_gain)
