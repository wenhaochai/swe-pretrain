"""init-24/m01-pms-qk: embed-free merge, post_mlp_scale parity + q-k self-match (both at full strength).

The bit-exact union of init-01/exp05-post-mlp-scale-parity (job 40) and init-03/exp04-gqa-qk-selfmatch (job 43);
the parts are in `parts.py`. No random numbers.
"""
import parts

RECIPE = (("post_mlp", 1.0), ("qk", 1.0))


def init_weights(model, cfg, seed):
    parts.apply(model, cfg, seed, RECIPE)
