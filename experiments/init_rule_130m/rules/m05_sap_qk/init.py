"""Embed-free merge of two 300m-confirmed parts at full strength:
`sliding_attn_scale_parity` (300m 0.14225) and `qk_selfmatch_one_head` (300m 0.14287).

The bit-exact union of `sliding_attn_scale_parity` and `qk_selfmatch_one_head`;
the parts are in `parts.py`. No random numbers.
"""
import parts

RECIPE = (("sap", 1.0), ("qk", 1.0))


def init_weights(model, cfg, seed):
    parts.apply(model, cfg, seed, RECIPE)
