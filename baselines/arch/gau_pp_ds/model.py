"""GAU++ with DualSurface lexical slice sharing (`gau_pp_ds`): multi-head hybrid Gated Attention Unit trunk for the SWE-PreTrain ~130M architecture ablation.

Source: multi-head hybrid GAU (`MHGAU`) trunk and `DualSurface` lexical slice sharing developed by the SWE-PreTrain
speedrun autoresearch agents (extending Gated Attention Units, Hua et al., 2022, arXiv:2202.10447). This module ports
the architecture trunk in eager PyTorch (matching the fused Triton kernel semantics), scaled to `d_model = 512` and
`22.93M` non-embedding parameters (`6` layers, `8` heads of `64`, `mlp_dim = 1,120`) under the `baselines/qwen3_130m`
trainer and schedule without recipe-level additions (custom BPE, extra data, role loss weights, MTP, z-loss, or SWA).

One GAU++ layer (`x [N, d]` residual stream, `x0 = RMSNorm(embedding)`, `H = KV` heads of `head_dim = 64`, 2 gate groups):
  h   = RMSNorm(1.1 x + 0.1 x0 [+ 1.0 skip])            learned scalars; the residual stream itself stays x
  U   = silu(h W_u) [H, 2, 64]     V0 = h W_v     Q = h W_q     K = h W_k     VE = x0 W_ve
  s   = sigmoid(h[:32] G_ve) per head                  LexMix-V: V = 2(1 - s) V0 + 2 s VE
  Q,K = per-head RMSNorm with weight; partial RoPE on dims 0..31 at in-document positions (theta 1e6)
  recency: Q[15] = 8 r_lin, Q[31] = 8 r_log; K[15] = pos/65536, K[31] = log1p(pos/16)/8.318 (learned key-position bias)
  holo (layers with window >= 4096, full, or layer % 6 >= 2), dims 32..63:
        heads 0..H/4-1:  Q += a_q VE, K += a_k VE
        other heads:     Q, K += a VE; complex 16-dim leaky state s_t = x_t + g e^{i theta} s_{t-1} (reset at each
                         document start), RMS-normalized; Q uses the state at t, K the state at t-1 (one-hop key shift)
  A V = softmax causal attention inside the document, sliding window per layer (1024, 2048, 4096, 8192, 2048, full)
  IsoCTW readout: e = log rms(A V) per head; c0 = s_iso sigmoid(e W0 + b0); c1 = 2 sigmoid(e W1 + b1)
        O = W_o [ (U_0 + c0) * (A V + beta_0 V),  U_1 * (A V + c1 beta_1 V) ]
  x   = x + RMSNorm(O);   x = x + RMSNorm(W_down(silu(W_gate m) * W_up m)),  m = RMSNorm(x)   (hybrid GAU + SwiGLU)
  U-net: layers L/2..L-1 add the outputs of layers L/2-1..0 (in reverse) into h through a learned scalar.
Model: embed -> L layers -> RMSNorm -> untied lm_head. DualSurface (`gau_pp_ds`, `dual_surface=True`): embed and
lm_head rows are composed from 4 channel slices (`[0:d/2]` token-private, `[d/2:3d/4]` lowercase-stem representative,
`[3d/4:7d/8]` digit-masked 3-byte prefix representative, `[7d/8:d]` digit-masked 3-byte suffix representative) and
folded into plain `embed` / `lm_head` matrices after training (zero extra parameters or FLOPs at inference).

Scoring interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_ID, EOS_ID = 128000, 128001
CONFIG = dict(
    vocab=128256, hidden=512, mlp_dim=1120, layers=6, heads=8, kv_heads=8, head_dim=64, gate_groups=2, rope_dim=32,
    ve_gate_dim=32, window_schedule=(1024, 2048, 4096, 8192, 2048, -1), unet_skips=True, global_shift_nope=True,
    diag_beta_low=0.05, diag_beta_high=0.80, use_ctw_isocopy=True, use_holo=True, use_lexmix_v=True,
    use_recency=True, use_lexsym_init=True, s_iso_init=0.25, ctw0_diag_init=0.5, ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82), atom_init=0.25, holo_levels=10, rope_theta=1000000.0, eps=1e-5, seq_len=32768,
    dual_surface=True,
)

_FA3 = None
COMPUTE_DTYPE = torch.bfloat16   # trunk compute dtype (bf16; the CPU tests set f32)


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def rms_norm(x, w, eps):
    # normalized and weighted in f32, then cast to the input dtype (as the Qwen3 130M baseline)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def rope_tables(T, rope_dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()   # [T, rope_dim] f32


def apply_partial_rope(xf, cos, sin, r_dim: int):
    """xf [N, H, hd] f32; rotate-half RoPE on the first r_dim dims; cos/sin [N, r_dim]."""
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], -1)
    return torch.cat([xr * cos[:, None, :] + rot * sin[:, None, :], xs], -1)


# ------------------------------------------------------------------------------------------------- holo state scan
def holo_scan(xr, xi, keep, ar, ai, levels: int):
    """Complex leaky state s_t = x_t + a s_{t-1} if keep[t] else x_t, for all t at once (Hillis-Steele scan).
    xr, xi [N, ..., Hh, 16] f32; keep [N] bool (False at every document start); ar, ai [Hh, 16] (|a| < 0.9).
    `levels` doublings sum lags < 2^levels exactly; |a|^(2^levels) < 0.9^1024 < 1e-46 is below f32 resolution,
    so 10 levels equal the sequential recurrence to f32 rounding."""
    N = xr.shape[0]
    shp = (N,) + (1,) * (xr.dim() - 1)
    m = keep.view(shp).to(xr.dtype)
    pr, pi = ar, ai
    d = 1
    for _ in range(levels):
        if d >= N:
            break
        zr = xr.new_zeros((d,) + xr.shape[1:])
        sr_p = torch.cat([zr, xr[:-d]], 0)
        si_p = torch.cat([zr, xi[:-d]], 0)
        xr, xi = xr + m * (pr * sr_p - pi * si_p), xi + m * (pr * si_p + pi * sr_p)
        m = m * torch.cat([m.new_zeros((d,) + m.shape[1:]), m[:-d]], 0)
        pr, pi = pr * pr - pi * pi, 2.0 * pr * pi
        d *= 2
    return xr, xi


def holo_apply(qf, kf, ve_f, keep, holo_logit, sc_q, sc_k, atom_q, atom_k, levels: int):
    """# SWE-PreTrain: Holo-PPM + AtomBridge on dims 32..63 (10-level parallel Hillis-Steele complex leaky scan)."""
    N, H, _ = qf.shape
    q_sz = H // 4
    q_hi = qf[:, :, 32:] + atom_q.view(1, H, 1) * ve_f[:, :, 32:]
    k_hi = kf[:, :, 32:] + atom_k.view(1, H, 1) * ve_f[:, :, 32:]
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(-1, 1)
    ar, ai = g * torch.cos(th).view(1, 16), g * torch.sin(th).view(1, 16)
    x = torch.stack([q_hi[:, q_sz:], k_hi[:, q_sz:]], 1)          # [N, 2, Hh, 32]
    sr, si = holo_scan(x[..., :16], x[..., 16:], keep, ar, ai, levels)
    rs = torch.rsqrt((sr * sr + si * si).sum(-1, keepdim=True) * (1.0 / 32.0) + 1e-4)
    y = torch.cat([sr * rs, si * rs], -1)
    yq = y[:, 0] * sc_q[q_sz:].float().view(1, -1, 1)
    yk = y[:, 1] * sc_k[q_sz:].float().view(1, -1, 1)
    v1 = keep.clone()
    v1[0] = False
    yk = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], 0) * v1.view(N, 1, 1).to(yk.dtype)   # one-hop key shift
    q_out = torch.cat([qf[:, :, :32], torch.cat([q_hi[:, :q_sz], yq], 1)], -1)
    k_out = torch.cat([kf[:, :, :32], torch.cat([k_hi[:, :q_sz], yk], 1)], -1)
    return q_out, k_out


def gau_pre(x, x0, skip, r_scale, x0_scale, skip_scale, ln, wu, wv, wq, wk, wve, veg, qn, kn, rec_lin, rec_log,
            holo_logit, holo_sq, holo_sk, atom_q, atom_k, cos, sin, keep, log_pos,
            H: int, KV: int, hd: int, r_dim: int, veg_dim: int, do_shift: bool, use_holo: bool, use_lexmix_v: bool,
            levels: int, eps: float):
    """# SWE-PreTrain: eager GAU++ pre-attention projections, LexMix-V, QK RMSNorm, partial RoPE, recency, and Holo-PPM."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = rms_norm(x_in, ln, eps)
    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt))
    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        v = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)
    else:
        v = v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)
    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)
    qf = apply_partial_rope(qf, cos, sin, r_dim)
    kf = apply_partial_rope(kf, cos, sin, r_dim)
    if rec_lin is not None:   # recency: learned per-head bias on the key's in-document position (linear and log)
        t_lin = (torch.exp(log_pos) - 1.0) * (16.0 / 65536.0)
        t_log = log_pos * (1.0 / 8.31801025)
        ones = torch.ones_like(t_lin).view(N, 1)
        qf = torch.cat([qf[:, :, :15], (8.0 * rec_lin.float()).view(1, H, 1).expand(N, H, 1), qf[:, :, 16:31],
                        (8.0 * rec_log.float()).view(1, H, 1).expand(N, H, 1), qf[:, :, 32:]], -1)
        kf = torch.cat([kf[:, :, :15], (t_lin.view(N, 1) * ones).view(N, 1, 1).expand(N, KV, 1), kf[:, :, 16:31],
                        t_log.view(N, 1, 1).expand(N, KV, 1), kf[:, :, 32:]], -1)
    if use_holo:
        qf, kf = holo_apply(qf, kf, ve.view(N, KV, hd).float(), keep, holo_logit, holo_sq, holo_sk, atom_q, atom_k,
                            levels)
    elif do_shift and r_dim < hd:   # NoPE dims of K shifted one token back (full-attention layers without holo)
        k_hi = kf[:, :, r_dim:]
        k_prev = torch.cat([torch.zeros_like(k_hi[:1]), k_hi[:-1]], 0) * keep.view(N, 1, 1).to(k_hi.dtype)
        kf = torch.cat([kf[:, :, :r_dim], k_prev], -1)
    return u, v.contiguous(), qf.to(dt).contiguous(), kf.to(dt).contiguous()


def gau_post(x, u, av, v, diag_beta, wo, ln_post, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, KV: int, hd: int,
             eps: float):
    """# SWE-PreTrain: eager GAU++ post-attention readout with two gate groups per head and IsoCTW bypass."""
    N = x.shape[0]
    dt = x.dtype
    av_f, v_f = av.float(), v.float()
    db = diag_beta.view(1, KV, 2).float()
    u_f = u.view(N, KV, 2, hd).float()
    if w_ctw0 is not None:
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)   # [N, H] log-RMS of each head's attention output
        c0 = (torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float())) * s_iso.float().view(1, KV))
        c1 = 2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))
        g0 = (u_f[:, :, 0] + c0.unsqueeze(-1)) * (av_f + db[:, :, 0:1] * v_f)
        g1 = u_f[:, :, 1] * (av_f + (c1.unsqueeze(-1) * db[:, :, 1:2]) * v_f)
    else:
        g0 = u_f[:, :, 0] * (av_f + db[:, :, 0:1] * v_f)
        g1 = u_f[:, :, 1] * (av_f + db[:, :, 1:2] * v_f)
    gated = torch.stack([g0, g1], 2).reshape(N, -1).to(dt)
    o = F.linear(gated, wo.to(dt))
    return x + rms_norm(o, ln_post, eps)


def swiglu(x, ln, wg, wu, wd, ln_post, eps: float):
    dt = x.dtype
    m = rms_norm(x, ln, eps)
    act = (F.silu(F.linear(m, wg.to(dt)).float()) * F.linear(m, wu.to(dt)).float()).to(dt)
    return x + rms_norm(F.linear(act, wd.to(dt)), ln_post, eps)


_PRE, _POST, _MLP = gau_pre, gau_post, swiglu


def compile_blocks(**kw):
    """torch.compile the dense parts of a layer (attention stays eager: its cu_seqlens length varies per batch)."""
    global _PRE, _POST, _MLP
    _PRE, _POST, _MLP = torch.compile(gau_pre, **kw), torch.compile(gau_post, **kw), torch.compile(swiglu, **kw)


def _sdpa_varlen(q, k, v, cu_seqlens, window: int):
    """Exact f32 CPU reference: causal attention inside each document, key distance <= window when window > 0."""
    outs = []
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi, ki, vi = (t[a:b].transpose(0, 1).unsqueeze(0).float() for t in (q, k, v))
        idx = torch.arange(L, device=q.device)
        mask = idx[None, :] <= idx[:, None]
        if window > 0:
            mask = mask & ((idx[:, None] - idx[None, :]) <= window)
        yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask)
        outs.append(yi[0].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, 0)


def varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda:
        kw = dict(causal=True)
        if window > 0:
            kw["window_size"] = (window, 0)   # SWE-PreTrain: causal sliding window (keys at distance <= window)
        o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)
        return o[0] if isinstance(o, tuple) else o
    return _sdpa_varlen(q, k, v, cu_seqlens, window)


# --------------------------------------------------------------------------------------------------------- model
class GAUPPLayer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u, r_dim = c["gate_groups"], c["rope_dim"]
        assert H == KV and g_u == 2 and hd == 64 and r_dim == 32 and H % 4 == 0
        self.i, self.H, self.KV, self.hd, self.r_dim, self.eps = i, H, KV, hd, r_dim, c["eps"]
        self.veg_dim = min(int(c["ve_gate_dim"]), D)
        self.levels = int(c["holo_levels"])
        sched = c["window_schedule"]
        w = int(sched[i % len(sched)])
        self.window = -1 if (w < 0 or i == c["layers"] - 1) else w
        self.do_shift = bool(c["global_shift_nope"]) and self.window < 0
        self.use_skip = bool(c["unet_skips"]) and i >= c["layers"] // 2
        self.use_holo = bool(c["use_holo"]) and ((i % 6) >= 2 or self.window < 0 or self.window >= 4096)
        self.use_lexmix_v = bool(c["use_lexmix_v"])
        self.use_lexsym_init = bool(c["use_lexsym_init"])
        self.c = c
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.w_u = nn.Linear(D, EU, bias=False)
        self.w_v = nn.Linear(D, EKV, bias=False)
        self.w_q = nn.Linear(D, EQ, bias=False)
        self.w_k = nn.Linear(D, EKV, bias=False)
        self.w_o = nn.Linear(EU, D, bias=False)
        self.w_ve = nn.Linear(D, EKV, bias=False)
        self.ve_gate = nn.Parameter(torch.zeros(KV * self.veg_dim))
        self.diag_beta = nn.Parameter(torch.zeros(H * g_u))
        self.q_norm = nn.Parameter(torch.ones(EQ))
        self.k_norm = nn.Parameter(torch.ones(EKV))
        self.resid_scale = nn.Parameter(torch.ones(1))
        self.x0_scale = nn.Parameter(torch.ones(1))
        self.skip_scale = nn.Parameter(torch.ones(1)) if self.use_skip else None
        if c["use_recency"]:
            self.rec_lin, self.rec_log = nn.Parameter(torch.zeros(H)), nn.Parameter(torch.zeros(H))
        else:
            self.rec_lin = self.rec_log = None
        if self.use_holo:
            self.holo_logit = nn.Parameter(torch.zeros(H))
            self.holo_scale_q, self.holo_scale_k = nn.Parameter(torch.ones(H)), nn.Parameter(torch.ones(H))
            self.atom_q, self.atom_k = nn.Parameter(torch.zeros(H)), nn.Parameter(torch.zeros(H))
        else:
            self.holo_logit = self.holo_scale_q = self.holo_scale_k = self.atom_q = self.atom_k = None
        if c["use_ctw_isocopy"]:
            self.w_ctw0, self.b_ctw0 = nn.Parameter(torch.zeros(H * H)), nn.Parameter(torch.zeros(H))
            self.w_ctw1, self.b_ctw1 = nn.Parameter(torch.zeros(H * H)), nn.Parameter(torch.zeros(H))
            self.s_iso = nn.Parameter(torch.zeros(H))
        else:
            self.w_ctw0 = self.b_ctw0 = self.w_ctw1 = self.b_ctw1 = self.s_iso = None
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        M_ = int(c["mlp_dim"])
        self.w_gate = nn.Linear(D, M_, bias=False)
        self.w_up = nn.Linear(D, M_, bias=False)
        self.w_down = nn.Linear(M_, D, bias=False)
        self.mlp_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))

    @torch.no_grad()
    def init_vectors(self):
        """# SWE-PreTrain: GAU++ vector parameter initialization and LexSym Q->K NoPE copy."""
        c, H = self.c, self.H
        self.ve_gate.zero_()
        self.diag_beta.copy_(torch.linspace(c["diag_beta_low"], c["diag_beta_high"], 2).repeat(H))
        self.q_norm.fill_(1.0), self.k_norm.fill_(1.0)
        self.resid_scale.fill_(1.1), self.x0_scale.fill_(0.1)
        if self.skip_scale is not None:
            self.skip_scale.fill_(1.0)
        if self.rec_lin is not None:
            self.rec_lin.zero_(), self.rec_log.zero_()
        q_sz = H // 4
        if self.use_holo:
            t = torch.zeros(H)
            for qi, gv in enumerate(c["holo_gammas"][:3], start=1):
                p = min(max(gv / 0.90, 1e-4), 1.0 - 1e-4)
                t[qi * q_sz:(qi + 1) * q_sz] = math.log(p / (1.0 - p))
            self.holo_logit.copy_(t)
            self.holo_scale_q.fill_(1.0), self.holo_scale_k.fill_(1.0)
            a = torch.zeros(H)
            a[q_sz:] = c["atom_init"]
            self.atom_q.copy_(a), self.atom_k.copy_(a)
            if self.use_lexsym_init:   # holo heads: K's NoPE rows start equal to Q's
                wq_v = self.w_q.weight.view(H, self.hd, -1)
                wk_v = self.w_k.weight.view(H, self.hd, -1)
                wk_v[q_sz:, self.r_dim:, :].copy_(wq_v[q_sz:, self.r_dim:, :])
        if self.w_ctw0 is not None:
            self.w_ctw0.copy_((torch.eye(H) * c["ctw0_diag_init"]).reshape(-1))
            self.b_ctw0.fill_(c["ctw0_bias_init"])
            self.w_ctw1.zero_(), self.b_ctw1.zero_()
            self.s_iso.fill_(c["s_iso_init"])
        for p in (self.input_layernorm, self.post_gau_layernorm, self.mlp_layernorm, self.post_mlp_layernorm):
            p.fill_(1.0)

    def forward(self, x, x0, skip, cos, sin, keep, log_pos, cu_seqlens, max_seqlen):
        u, v, q, k = _PRE(x, x0, skip, self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
                          self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
                          self.ve_gate, self.q_norm, self.k_norm, self.rec_lin, self.rec_log, self.holo_logit,
                          self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, cos, sin, keep, log_pos,
                          self.H, self.KV, self.hd, self.r_dim, self.veg_dim, self.do_shift, self.use_holo,
                          self.use_lexmix_v, self.levels, self.eps)
        av = varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        x = _POST(x, u, av, v, self.diag_beta, self.w_o.weight, self.post_gau_layernorm, self.w_ctw0, self.b_ctw0,
                  self.w_ctw1, self.b_ctw1, self.s_iso, self.KV, self.hd, self.eps)
        return _MLP(x, self.mlp_layernorm, self.w_gate.weight, self.w_up.weight, self.w_down.weight,
                    self.post_mlp_layernorm, self.eps)


class GAUPP(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([GAUPPLayer(self.c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("surface_rows", None, persistent=False)   # DualSurface rows [V, 3] (training only)
        self._rope = None

    def set_surface_rows(self, rows):
        self.surface_rows = rows.to(self.embed.weight.device)

    @torch.no_grad()
    def init_weights(self, seed):
        """# SWE-PreTrain: baseline Qwen3 130M matrix init (truncated normal (-3, 3) / sqrt(fan_in); shared embed/lm_head draw)
        paired with GAU++ vector initialization."""
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve, blk.w_gate, blk.w_up, blk.w_down):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.init_vectors()
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)
        if self.surface_rows is not None:   # DualSurface: dead non-owner slice entries start (and stay) at zero
            zero_non_owner_(self.embed.weight, self.surface_rows)
            zero_non_owner_(self.lm_head.weight, self.surface_rows)

    def head_weight(self):
        W = self.lm_head.weight
        return compose_vocab(W, self.surface_rows) if self.surface_rows is not None else W

    @torch.no_grad()
    def fold_surface(self):
        """Fold the DualSurface slices into plain embed / lm_head (bit-exact); later lookups need no rows."""
        if self.surface_rows is not None:
            self.embed.weight.copy_(compose_vocab(self.embed.weight, self.surface_rows))
            self.lm_head.weight.copy_(compose_vocab(self.lm_head.weight, self.surface_rows))
            self.surface_rows = None

    def rope(self, device):
        if self._rope is None or self._rope[0].device != device:
            self._rope = rope_tables(self.c["seq_len"], self.c["rope_dim"], self.c["rope_theta"], device)
        return self._rope

    def hidden(self, ids, cu_seqlens, max_seqlen):
        """ids [N] (windows flattened), cu_seqlens [S+1] int32 document starts -> final-normed hidden [N, D] bf16."""
        N = ids.shape[0]
        dev = ids.device
        starts = torch.zeros(N, dtype=torch.bool, device=dev)
        starts[cu_seqlens[:-1].long()] = True
        seg = torch.cumsum(starts.long(), 0) - 1
        pos = torch.arange(N, device=dev) - cu_seqlens[:-1].long()[seg]    # position inside the document
        keep = ~starts
        cos_t, sin_t = self.rope(dev)
        cos, sin = cos_t.index_select(0, pos), sin_t.index_select(0, pos)
        log_pos = torch.log1p(pos.float() * (1.0 / 16.0))
        if self.surface_rows is not None:
            raw = surface_embed(ids, self.embed.weight, self.surface_rows).to(COMPUTE_DTYPE)
        else:
            raw = self.embed(ids).to(COMPUTE_DTYPE)
        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = len(self.layers) // 2
        skips, x = [], raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            x = blk(x, x0, sk, cos, sin, keep, log_pos, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb, head = self.embed.weight.numel(), self.lm_head.weight.numel()
        return {"total_params": total, "embed_params": emb, "lm_head_params": head,
                "embed_plus_head_params": emb + head, "non_embed_params": total - emb - head,
                "active_non_embed_params": total - emb - head}


def doc_boundaries(ids_2d):
    """ids [B, T] -> cu_seqlens int32 over the flattened B*T tokens: a document starts at every window start and after
    every EOS."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == EOS_ID
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    return cu, int((cu[1:] - cu[:-1]).max())


# ---------------------------------------------------------------------- DualSurface lexical slice sharing (# SWE-PreTrain)
_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def _byte_decoder():
    """Inverse of the GPT-2 byte-level BPE byte -> unicode map used by the Llama 3 tokenizer."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def surface_rows_from_pieces(pieces, specials=()):
    """# SWE-PreTrain: DualSurface [V, 3] int64 representative token rows (lowercase stem, prefix-3, suffix-3) on Llama 3 BPE.
    Each group maps to the lowest token id sharing that key; special tokens map only to themselves."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special = set(int(s) for s in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        norm = raw.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            num = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            keys = ((0, raw), (1, raw), (2, raw))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def build_surface_rows(tokenizer_json, vocab):
    """DualSurface rows on the Llama 3 vocabulary: the bytes of every BPE token; the 256 added special tokens and any
    id without a token own only themselves."""
    with open(tokenizer_json) as f:
        tj = json.load(f)
    dec = _byte_decoder()
    pieces = [b""] * vocab
    for s, i in tj["model"]["vocab"].items():
        if i < vocab:
            pieces[i] = bytes(dec[ch] for ch in s)
    specials = [t["id"] for t in tj.get("added_tokens", []) if t["id"] < vocab]
    return surface_rows_from_pieces(pieces, specials)


def _slices(d):
    return d // 2, (3 * d) // 4, (7 * d) // 8


def surface_embed(ids, weight, rows):
    d = weight.shape[1]
    s1, s2, s3 = _slices(d)
    idx = rows.index_select(0, ids)
    return torch.cat((weight[:, :s1].index_select(0, ids), weight[:, s1:s2].index_select(0, idx[:, 0]),
                      weight[:, s2:s3].index_select(0, idx[:, 1]), weight[:, s3:].index_select(0, idx[:, 2])), -1)


def compose_vocab(weight, rows):
    d = weight.shape[1]
    s1, s2, s3 = _slices(d)
    return torch.cat((weight[:, :s1], weight[:, s1:s2].index_select(0, rows[:, 0]),
                      weight[:, s2:s3].index_select(0, rows[:, 1]), weight[:, s3:].index_select(0, rows[:, 2])), -1)


@torch.no_grad()
def zero_non_owner_(weight, rows):
    d = weight.shape[1]
    s1, s2, s3 = _slices(d)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != rows[:, 0], s1:s2] = 0.0
    weight[idx != rows[:, 1], s2:s3] = 0.0
    weight[idx != rows[:, 2], s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW, rows):
    """In place: the gradient w.r.t. the composed matrix -> the gradient w.r.t. the stored matrix (adjoint of
    compose_vocab); every slice's gradient is summed onto its owner row."""
    d = gW.shape[1]
    s1, s2, s3 = _slices(d)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        buf = torch.zeros_like(gW[:, lo:hi])
        buf.index_add_(0, rows[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


def surface_owner_rows(uniq, rows):
    """Embedding rows that receive a gradient when the batch holds token ids `uniq` (the ids and their owners)."""
    return torch.unique(torch.cat([uniq, rows.index_select(0, uniq).flatten()]))


# ---------------------------------------------------------------------------------------------------------- scorer
class _M:
    """SWE-PreTrain scoring model wrapper."""

    def __init__(self, model, tok, device, context):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None   # training windows start anywhere in a session, without an added BOS
        self.context = context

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
        h = self.model.hidden(ids.flatten(), cu, mx)
        W = self.model.head_weight().to(h.dtype)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    from tokenizers import Tokenizer
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = json.load(f)
    model = GAUPP(cfg["model"]).to(device)   # DualSurface weights are saved folded: plain embed / lm_head
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"])
