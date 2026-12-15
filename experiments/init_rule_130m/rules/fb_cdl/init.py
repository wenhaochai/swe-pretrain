"""Merge factorial cell C+D+L: bit-exact union of 3 robust 300m rules.

Parts are byte-identical copies of the scored files, called in the fixed order C, N, L, D:
  C: full K sibling consensus (init-19/full-centroid, eaad149c)
  L: MLP lag mobility (init-30, as init-10/s1-mlplag-300m, b56a62ce)
  D: disjoint writes (init-33/complementary, 4ae18a28)
N runs before L, so it reads the reference down_proj. D runs after L, so D's masked
sliding post_attn_scale replaces L's uniform fill (the one shared tensor; see MERGE.md).
"""
import part_c
import part_l
import part_d


def init_weights(model, cfg, seed):
    part_c.init_weights(model, cfg, seed)
    part_l.init_weights(model, cfg, seed)
    part_d.init_weights(model, cfg, seed)
