"""Merge factorial cell C+D+L: union of 3 single-factor 300m rules.

Parts are byte-identical copies of the scored files, called in the fixed order C, L, D:
  C: full K sibling consensus (`full_k_sibling_consensus`)
  L: MLP lag mobility (`sap_mlp_lag_mobility`)
  D: disjoint writes (`sap_disjoint_writes`)
D runs after L, so D's masked sliding `post_attn_scale` replaces L's uniform fill (the one shared tensor).
"""
import part_c
import part_l
import part_d


def init_weights(model, cfg, seed):
    part_c.init_weights(model, cfg, seed)
    part_l.init_weights(model, cfg, seed)
    part_d.init_weights(model, cfg, seed)
