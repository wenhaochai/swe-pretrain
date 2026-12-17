"""Embed-free merge: `post_mlp_scale_parity` + `qk_selfmatch_one_head` (both at full strength).

The bit-exact union of `post_mlp_scale_parity` and `qk_selfmatch_one_head`;
the parts are in `parts.py`. No random numbers.
"""
import parts

RECIPE = (("post_mlp", 1.0), ("qk", 1.0))


def init_weights(model, cfg, seed):
    parts.apply(model, cfg, seed, RECIPE)
