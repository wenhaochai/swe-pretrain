"""Reference init rule of the swarm recipe (Inkling 2, MuonH): exactly what `Inkling2Mini.init_weights(seed)` does.

The judge calls `init_weights(model, cfg, seed)` once, under `torch.no_grad()`, on CPU, after the reference init has
already run (so every tensor you leave alone keeps its reference value). Write every tensor you want in place
(`p.copy_(...)`, `p.fill_(...)`, `p.mul_(...)`). Do not change shapes or dtypes.

`cfg["roles"][name]` says what each parameter is: `group` (`muonh` / `adamh_head`: Frobenius norm pinned to the init
value for the whole run; `adam`: free), `kind`, `layer`, `layer_kind` (`sliding` / `full`), `shape`, `fan_in`,
`fan_out`, `follows` (what comes after it in the forward pass) and `ref_init`.

This file reproduces the reference state_dict bit-exactly for the same seed: same generators, same draw order
(embed; then per layer every block matrix in module order, then the random short-conv taps; lm_head on its own
generator seeded `seed + 10007`).
"""
import math

import torch


def _tn(shape, gen):
    t = torch.empty(shape)
    return torch.nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)


def init_weights(model, cfg, seed):
    P = dict(model.named_parameters())
    R = cfg["roles"]
    D = cfg["hidden"]
    sconv_std = cfg["sconv_init_std"]
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Embedding (Adam, free): trunc_normal / D.
    P["embed.weight"].copy_(_tn(R["embed.weight"]["shape"], g) / D)
    # lm_head (AdamH, norm pinned): its own generator, trunc_normal / sqrt(D).
    g_head = torch.Generator(device="cpu").manual_seed(seed + 10007)
    P["lm_head.weight"].copy_(_tn(R["lm_head.weight"]["shape"], g_head) / math.sqrt(D))

    # Top-level vectors.
    P["embed_norm"].fill_(1.0)
    if "smear_proj" in P:
        P["smear_proj"].zero_()
        P["smear_bias"].fill_(-2.0)
    P["norm"].fill_(1.0)
    P["final_input_query"].zero_()
    if "message_queries" in P:
        P["message_queries"].zero_()

    # Blocks: the reference draws all block matrices of a layer first (module order), then its random short-conv taps.
    for li in range(cfg["layers"]):
        names = [n for n in cfg["params"] if R[n]["layer"] == li]
        for n in names:
            r = R[n]
            if len(r["shape"]) == 2 and r["group"] == "muonh":   # every block nn.Linear: trunc_normal / sqrt(fan_in)
                P[n].copy_(_tn(r["shape"], g) / math.sqrt(r["fan_in"]))
        for n in names:
            r = R[n]
            leaf = n.split(".", 2)[2]
            if r["kind"] == "attn_res_query":
                P[n].zero_()
            elif r["kind"] == "gain":
                P[n].fill_(1.0)
            elif r["kind"] == "sconv_taps":
                if r["ref_init"].startswith("trunc_normal"):     # k_sconv, v_sconv (sliding), post_attn/mlp_sconv
                    P[n].copy_(_tn(r["shape"], g) * sconv_std)
                else:                                            # full layers' static taps of the dynamic conv
                    P[n].zero_()
            elif leaf in ("q_scale", "rel_scale"):
                P[n].fill_(1.0)
            elif leaf == "post_attn_scale":
                P[n].fill_(cfg["attn_out_scale_init"])
            elif leaf == "post_mlp_scale":
                P[n].fill_(cfg["mlp_out_scale_init"])
