"""Campaign `init`: the frozen Inkling 2 model, the ladder sizes and the `cfg` dict an init rule receives.

Shared by the trusted judge (`nanotb.init_trusted`), the untrusted-code runner (`nanotb.init_gen`, which runs only inside
the Level-2 sandbox) and the agents' CPU check (`/task/tools/init_check.py`). Importing this module runs no submission
code.

`cfg` (a plain, JSON-serializable dict) holds the size name, `layers`, `hidden`, `inter`, `heads`, `kv_heads`,
`head_dim`, `vocab`, `kinds` (per layer `sliding` or `full`), the forward constants (clips, softcaps, short-conv taps,
sublayer scale inits), `model_config` (the full frozen model config), `params` (every parameter name in
`model.named_parameters()` order) and `roles`: for every parameter name its optimizer `group` (`muonh` = Frobenius norm
pinned to its init value, `adamh_head` = norm pinned, `adam` = free), `pinned`, `kind`, `layer`, `layer_kind`, `shape`,
`fan_in`, `fan_out`, `follows` (what comes after it in the forward pass) and `ref_init` (what the reference rule does).
"""
import importlib
import json
import os
import sys

SIZES_ALL = ("130m", "300m", "520m", "1_2b")
SCORED_SIZE = "130m"
CHECK_SIZES = ("130m", "300m")
SEQ_LEN = 32768

# What follows each block matrix in the frozen forward pass (ink/code/model.py).
_BLOCK_LINEAR = {
    "q_proj": ("query", ["adam_scalar:q_scale", "qk_l2_clip"]),
    "k_proj": ("key", ["sconv", "qk_l2_clip"]),
    "v_proj": ("value", ["sconv", "rmsnorm"]),
    "k_sconv_proj": ("dyn_sconv_proj", ["dynamic_sconv_taps"]),
    "v_sconv_proj": ("dyn_sconv_proj", ["dynamic_sconv_taps"]),
    "o_gate_proj": ("out_gate", ["sigmoid_gate"]),
    "o_proj": ("attn_out", ["sconv", "adam_scalar:post_attn_scale", "residual"]),
    "sink_proj": ("sink", ["sink_logit"]),
    "rel_linear": ("rel_query", ["adam_scalar:rel_scale", "rel_l2_clip"]),
    "rel_proj": ("rel_table", ["rel_bias_logit"]),
    "gate_proj": ("mlp_gate", ["softcap:mlp_gate_softcap", "sigmoid"]),
    "up_proj": ("mlp_up", ["softcap:mlp_up_softcap"]),
    "down_proj": ("mlp_out", ["sconv", "adam_scalar:post_mlp_scale", "residual"]),
}
# Block vectors and taps (all Adam, free).
_BLOCK_OTHER = {
    "attn_res_query": ("attn_res_query", ["block_attn_res_softmax"], "zeros"),
    "mlp_res_query": ("attn_res_query", ["block_attn_res_softmax"], "zeros"),
    "input_layernorm": ("gain", ["rmsnorm_gain"], "ones"),
    "q_input_layernorm": ("gain", ["rmsnorm_gain"], "ones"),
    "k_input_layernorm": ("gain", ["rmsnorm_gain"], "ones"),
    "v_input_layernorm": ("gain", ["rmsnorm_gain"], "ones"),
    "post_attention_layernorm": ("gain", ["rmsnorm_gain"], "ones"),
    "q_scale": ("adam_scalar", ["qk_l2_clip"], "ones"),
    "rel_scale": ("adam_scalar", ["rel_l2_clip"], "ones"),
    "k_sconv": ("sconv_taps", ["sconv_residual"], "trunc_normal*sconv_init_std"),
    "v_sconv": ("sconv_taps", ["sconv_residual"], "trunc_normal*sconv_init_std"),
    "k_sconv_static": ("sconv_taps", ["dynamic_sconv_residual"], "zeros"),
    "v_sconv_static": ("sconv_taps", ["dynamic_sconv_residual"], "zeros"),
    "post_attn_sconv": ("sconv_taps", ["sconv_residual"], "trunc_normal*sconv_init_std"),
    "post_mlp_sconv": ("sconv_taps", ["sconv_residual"], "trunc_normal*sconv_init_std"),
    "post_attn_scale": ("adam_scalar", ["residual"], "attn_out_scale_init"),
    "post_mlp_scale": ("adam_scalar", ["residual"], "mlp_out_scale_init"),
}
_TOP = {
    "embed.weight": ("embed", "adam", ["dualsurface_zero_non_owner", "rmsnorm:embed_norm"],
                     "trunc_normal/hidden (independent of lm_head)"),
    "embed_norm": ("gain", "adam", ["rmsnorm_gain"], "ones"),
    "smear_proj": ("smear", "adam", ["sigmoid_gate"], "zeros"),
    "smear_bias": ("smear", "adam", ["sigmoid_gate"], "-2"),
    "message_queries": ("attn_res_query", "adam", ["block_attn_res_softmax"], "zeros"),
    "final_input_query": ("attn_res_query", "adam", ["block_attn_res_softmax"], "zeros"),
    "norm": ("gain", "adam", ["rmsnorm_gain", "lm_head"], "ones"),
    "lm_head.weight": ("head", "adamh_head", ["dualsurface_zero_non_owner", "logits"],
                       "trunc_normal/sqrt(hidden), own generator seed+10007"),
}


def default_ink_dir():
    """The frozen trainer copy: `$NANOTB_INIT_INK`, else `<root>/ink` (live deploy), else the repo copy."""
    env = os.environ.get("NANOTB_INIT_INK", "").strip()
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (os.path.join(root, "ink"), os.path.join(root, "nanosft", "init", "ink"), "/task/ink"):
        if os.path.isfile(os.path.join(cand, "train_ot_ink.py")):
            return cand
    return os.path.join(root, "nanosft", "init", "ink")


def load_frozen(ink_dir):
    """Import the frozen `train_ot_ink` (SIZES, build_model_config) and `model` modules from `ink_dir`."""
    ink_dir = os.path.abspath(ink_dir)
    for p in (os.path.join(ink_dir, "code"), ink_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    T = importlib.import_module("train_ot_ink")
    M = importlib.import_module("model")
    if os.path.dirname(os.path.abspath(T.__file__)) != ink_dir:
        raise RuntimeError(f"train_ot_ink imported from {T.__file__}, not from {ink_dir}")
    return T, M


def build_model(ink_dir, tokenizer_path, size, device="cpu"):
    """The frozen `Inkling2Mini` for a ladder size on `device` (weights uninitialized). Returns (model, mcfg, ctok)."""
    if size not in SIZES_ALL:
        raise ValueError(f"size must be one of {SIZES_ALL}, not {size!r}")
    T, M = load_frozen(ink_dir)
    ctok = M.CopyTikTok.load(tokenizer_path)
    mcfg = T.build_model_config(size, ctok, SEQ_LEN, act_ckpt=False)
    model = M.Inkling2Mini(mcfg).to(device)
    return model, mcfg, ctok


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return str(v)


def roles_table(model):
    """{param name: role dict} for every parameter of the frozen model (see module docstring)."""
    c = model.c
    out = {}
    for name, p in model.named_parameters():
        shape = list(p.shape)
        r = {"shape": shape, "fan_in": int(shape[-1]) if len(shape) >= 2 else None,
             "fan_out": int(shape[0]) if len(shape) >= 2 else None, "layer": None, "layer_kind": None}
        if name in _TOP:
            kind, group, follows, ref = _TOP[name]
            r.update(kind=kind, group=group, follows=list(follows), ref_init=ref)
        elif name.startswith("layers."):
            parts = name.split(".")
            li = int(parts[1])
            blk = model.layers[li]
            r["layer"] = li
            r["layer_kind"] = "sliding" if blk.is_sliding else "full"
            leaf = parts[2]
            if len(parts) == 4 and parts[3] == "weight" and leaf in _BLOCK_LINEAR:
                kind, follows = _BLOCK_LINEAR[leaf]
                follows = list(follows)
                if leaf in ("q_proj", "rel_linear") and not blk.is_sliding:
                    follows.append("log_length_scale")
                r.update(kind=kind, group="muonh", follows=follows, ref_init="trunc_normal/sqrt(fan_in)")
            elif leaf.endswith("_msg_gate"):
                r.update(kind="msg_gate", group="muonh" if p.ndim == 2 else "adam", follows=["message_gate"],
                         ref_init="trunc_normal/sqrt(fan_in)")
            elif leaf in _BLOCK_OTHER and len(parts) == 3:
                kind, follows, ref = _BLOCK_OTHER[leaf]
                r.update(kind=kind, group="adam", follows=list(follows), ref_init=ref)
            else:
                raise KeyError(f"no role for parameter {name}")
        else:
            raise KeyError(f"no role for parameter {name}")
        # The optimizer's own rule (optim_zero1.ShardedInklingMuonH): 2-D block params are MuonH, lm_head is AdamH,
        # everything else (embed + every non-2-D param) is Adam. Keep the table consistent with it.
        exp = ("muonh" if (name.startswith("layers.") and p.ndim == 2) else
               "adamh_head" if name == "lm_head.weight" else "adam")
        if r["group"] != exp:
            raise AssertionError(f"role table says {r['group']} for {name}, optimizer uses {exp}")
        r["pinned"] = r["group"] in ("muonh", "adamh_head")
        out[name] = r
    return out


def make_cfg(model, size):
    """The plain dict passed to a submission's `init_weights(model, cfg, seed)`."""
    c = model.c
    kinds = ["sliding" if blk.is_sliding else "full" for blk in model.layers]
    keys = ("layers", "hidden", "inter", "heads", "kv_heads", "head_dim", "vocab", "bos_id", "eos_id", "eot_id",
            "qk_l2_clip_threshold", "rel_l2_clip_threshold", "mlp_gate_softcap", "mlp_up_softcap", "sconv_kernel_size",
            "sconv_init_std", "d_rel", "rel_extent", "sliding_window_size", "n_layers_per_attn_res_block",
            "attn_out_scale_init", "mlp_out_scale_init", "eps", "indep_head", "use_smear", "sublayer_scale")
    cfg = {"size": size}
    for k in keys:
        cfg[k] = _jsonable(c.get(k))
    cfg["kinds"] = kinds
    cfg["model_config"] = {k: _jsonable(v) for k, v in c.items()}
    cfg["params"] = [n for n, _ in model.named_parameters()]
    cfg["roles"] = roles_table(model)
    return cfg


def reference_init(model, seed):
    """The frozen reference rule (`Inkling2Mini.init_weights`)."""
    import torch
    with torch.no_grad():
        model.init_weights(int(seed))
    return model


def frobenius_norms(sd):
    """{name: float Frobenius (L2) norm} of a state_dict, in float64."""
    return {k: float(v.detach().double().norm().item()) for k, v in sd.items()}


def cfg_summary(cfg):
    """Short human-readable summary of `cfg` (for logs)."""
    return (f"{cfg['size']}: {cfg['layers']} layers x {cfg['hidden']} (inter {cfg['inter']}, heads {cfg['heads']}/"
            f"{cfg['kv_heads']} x {cfg['head_dim']}), {len(cfg['params'])} params, "
            f"{sum(1 for r in cfg['roles'].values() if r['pinned'])} pinned")
