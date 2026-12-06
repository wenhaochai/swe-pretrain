"""Qwen3 130M base + speedrun U-net skip connections (`qwen3_plus_unet_skips`).

Base: baselines/qwen3_130m/model.py (6L MHA 8/8, hd=64, hidden=512, SwiGLU inter=1792, QK-norm, hybrid RMSNorm, RoPE 500k).
Added component (one component only, shapes adapted):
  Learned U-net skip connections across encoder -> decoder layers from modded-nanogpt speedrun #44
  (`baselines/speedrun/44_2025-10-31_AdamSyncGradientHook/train.py` lines 954-960, 997, 1008-1031; `model.py`
  lines 177, 207-209, 226-231; latest record with U-net skip connections before #45 replaced them with a single
  attention-less layer bypass; all-layer indexing as in `baselines/speedrun/34_2025-09-18_Smear/model.py` lines 178, 209-228):
    n = layers // 2 (= 3)
    skip_weights: nn.Parameter of shape (n,), initialized to -1.5 (sigmoid(-1.5) = 0.1824)
    encoder (i < n):  x = layers[i](x); skip_connections.append(x)
    decoder (i >= n): x = x + torch.sigmoid(skip_weights[i - n]) * skip_connections.pop(); x = layers[i](x)

Scoring interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_ID, EOS_ID = 128000, 128001
CONFIG = dict(vocab=128256, hidden=512, inter=1792, layers=6, heads=8, kv_heads=8, head_dim=64, rope_theta=500000.0,
              eps=1e-5, seq_len=32768, skip_init=-1.5)

_FA3 = None


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def rms_norm(x, w, eps):
    # Normalized and weighted in f32, then cast to the input dtype (prevents NaNs in compiled bf16 norm-weight grads).
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def rope_tables(T, head_dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()   # [T, head_dim] f32


def apply_rope(x, cos, sin):
    # x [N, H, D] (N tokens), cos/sin [N, D]
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa):
    """# SWE-PreTrain: exact f32-accumulated varlen causal attention fallback for CPU checks and CPU scoring."""
    outs = []
    idx64 = torch.arange(64, device=q.device)
    for i in range(cu_seqlens.numel() - 1):
        a, b = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            mask = (t0 + idx64)[:, None] >= torch.arange(t1, device=q.device)[None, :]
            ot = F.scaled_dot_product_attention(qs[:, :, t0:t1], ks[:, :, :t1], vs[:, :, :t1],
                                                attn_mask=mask, enable_gqa=enable_gqa)
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        self.H, self.KV, self.hd, self.eps = H, KV, hd, c["eps"]
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen):
        # x [N, D] bf16 (all windows of this rank flattened); cu_seqlens [S+1] int32 document boundaries
        q, k, v = _PRE(x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                       self.q_norm, self.k_norm, cos, sin, self.H, self.KV, self.hd, self.eps)
        if x.is_cuda:
            o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa=(self.H != self.KV))
        return _POST(x, o, self.o_proj.weight, self.post_attn_layernorm, self.post_attention_layernorm,
                     self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, self.post_mlp_layernorm, self.eps)


def block_pre(x, ln, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float):
    N = x.shape[0]
    h = rms_norm(x, ln, eps).to(torch.bfloat16)
    q = F.linear(h, wq.to(torch.bfloat16)).view(N, H, hd)
    k = F.linear(h, wk.to(torch.bfloat16)).view(N, KV, hd)
    v = F.linear(h, wv.to(torch.bfloat16)).view(N, KV, hd)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return q, k, v


def block_post(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float):
    N = x.shape[0]
    a = F.linear(o.reshape(N, -1), wo.to(torch.bfloat16))
    x = x + rms_norm(a, ln_pa, eps)
    h = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(torch.bfloat16))) * F.linear(h, wu.to(torch.bfloat16)), wd.to(torch.bfloat16))
    return x + rms_norm(m, ln_pm, eps)


_PRE, _POST = block_pre, block_post


def compile_blocks(**kw):
    """torch.compile the dense parts of a block (attention stays eager: its cu_seqlens length varies per batch)."""
    global _PRE, _POST
    _PRE, _POST = torch.compile(block_pre, **kw), torch.compile(block_post, **kw)


class Qwen3(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert c["layers"] % 2 == 0, "U-net skip connections require an even number of layers"
        self.n_half = c["layers"] // 2
        self.embed = nn.Embedding(c["vocab"], c["hidden"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        # SWE-PreTrain: speedrun #44 lines 959-960 & 997: learned skip_weights initialized to -1.5 (sigmoid(-1.5) = 0.1824)
        self.skip_weights = nn.Parameter(torch.full((self.n_half,), float(c.get("skip_init", -1.5))))
        self.norm = nn.Parameter(torch.ones(c["hidden"]))
        self.lm_head = nn.Linear(c["hidden"], c["vocab"], bias=False)

    @torch.no_grad()
    def init_weights(self, seed):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))          # shares initial normal draw with embed
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        for n, p in self.named_parameters():
            if p.ndim == 1:
                p.fill_(1.0)
        # SWE-PreTrain: preserve record #44's -1.5 skip_weights init after the 1-D norm fill
        self.skip_weights.fill_(float(self.c.get("skip_init", -1.5)))

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        """ids [N] (windows flattened) -> final-normed hidden states [N, D] in bf16."""
        x = self.embed(ids).to(torch.bfloat16)
        # SWE-PreTrain: speedrun #44 lines 1009-1031 (all-layer U-net as in #34 lines 209-228): 0->5, 1->4, 2->3
        skip_connections = []
        n = self.n_half
        for i, blk in enumerate(self.layers):
            if i >= n:
                gate = torch.sigmoid(self.skip_weights[i - n]).to(x.dtype)
                x = x + gate * skip_connections.pop()
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
            if i < n:
                skip_connections.append(x)
        return rms_norm(x, self.norm, self.c["eps"])


def param_counts(model):
    """Return total, embedding, lm_head, non_embedding, and active_non_embedding parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    head = model.lm_head.weight.numel()
    non_emb = total - emb - head
    return {
        "total_params": total,
        "embed_params": emb,
        "lm_head_params": head,
        "embedding_plus_head_params": emb + head,
        "non_embedding_params": non_emb,
        "active_non_embedding_params": non_emb,
    }


def doc_boundaries(ids_2d):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over the flattened B*T tokens: a document starts at every window
    start and after every EOS."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == EOS_ID
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


class _M:
    """SWE-PreTrain scoring model wrapper."""

    def __init__(self, model, tok, device, context):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None   # training windows start anywhere in a session, without an added BOS
        self.context = context
        self._rope = rope_tables(context, model.c["head_dim"], model.c["rope_theta"], device)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text):
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids)
        cos, sin = self._rope[0][:T].repeat(B, 1), self._rope[1][:T].repeat(B, 1)
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx)
        W = self.model.lm_head.weight.to(torch.bfloat16)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    from tokenizers import Tokenizer
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = Qwen3(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"])
