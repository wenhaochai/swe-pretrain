"""Match full-attention dynamic_sconv to sliding static_sconv under pinned MuonH radii.

In frozen Inkling 2 (model.py:635-682, 928-935, 1280-1294):
1. Sliding layers draw k_sconv, v_sconv ~ trunc_normal * sconv_init_std (0.02) and divide
   static_sconv(x) = (conv_K(x) + x) / sqrt(K + 1) with K = sconv_kernel_size (= 4).
2. Full-attention layers zero k_sconv_static, v_sconv_static and divide
   dynamic_sconv(x, dyn_in) = (dyn_conv_K(x, dyn_in) + x) / sqrt(2*K + 1),
   but k_sconv_proj and v_sconv_proj (nn.Linear(D, KV * K), group='muonh', pinned=True)
   fell into the generic nn.Linear loop (trunc_normal / sqrt(D)) without * sconv_init_std.
   Since ||dyn_in||_2 = sqrt(D), each dynamic tap has step-0 std = 1.0 (50x sconv_init_std),
   corrupting full-attention keys/values and pinning ||dyn_sconv_proj||_F 50x too large.
3. Scaling dyn_sconv_proj by sconv_init_std restores 99.9% full-attention K/V fidelity.
   For values, unweighted_rms_norm_f32(v_conv) absorbs the 1/sqrt(2*K + 1) divisor;
   for unnormalized keys k = l2_clip(k_conv, qk_clip), scaling full-layer k_proj by
   sqrt((2*K + 1) / (K + 1)) restores exact sliding/full step-0 key-norm and QK-std parity.
"""
import math


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    sconv_std = float(cfg["sconv_init_std"])
    k_taps = int(cfg["sconv_kernel_size"])
    full_key_parity = math.sqrt((2.0 * k_taps + 1.0) / (k_taps + 1.0))
    for name, param in model.named_parameters():
        role = roles[name]
        kind = role["kind"]
        if kind == "dyn_sconv_proj":
            param.mul_(sconv_std)
        elif kind == "key" and role["layer_kind"] == "full":
            param.mul_(full_key_parity)
