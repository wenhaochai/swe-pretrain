"""init-24/m05-sap-qk: embed-free merge of the two largest 300m-confirmed parts at full strength: sliding-layer
post_attn_scale parity (init-05, 300m 0.14225) and q-k self-match (init-03, 300m 0.14287).

The bit-exact union of init-05/exp06-sliding-attn-scale-parity (job 54) and init-03/exp04-gqa-qk-selfmatch (job 43);
the parts are in `parts.py`. No random numbers.
"""
import parts

RECIPE = (("sap", 1.0), ("qk", 1.0))


def init_weights(model, cfg, seed):
    parts.apply(model, cfg, seed, RECIPE)
