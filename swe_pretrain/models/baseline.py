"""Inference-only dense Transformer ladder (SWE-PreTrain baseline: 22.8M, 103M, 340M, 906M).

Architecture:
  - Token embedding -> L hybrid-norm Transformer blocks -> final RMSNorm -> untied linear LM head.
  - Each block applies pre-attention RMSNorm, per-head Q/K RMSNorm, rotate-half RoPE (theta = 500,000,
    window-relative positions 0..T-1), causal per-document attention (new document after EOS = 128001),
    post-attention RMSNorm before residual add, pre-MLP RMSNorm, SwiGLU MLP, and post-MLP RMSNorm before
    residual add.
  - Vocabulary size 128,256 (Llama 3 BPE), context window 32,768 tokens.
  - Uses FlashAttention-3 varlen on Hopper CUDA GPUs when `kernels` is available, and falls back to plain
    PyTorch `scaled_dot_product_attention` on CPU, other GPUs, or when `SWE_PRETRAIN_NO_FAST_KERNELS=1`.

Scoring and inference interface:
  `load(out_dir, device="cuda") -> M` with `tokenize`, `detokenize`, `token_offsets`, `bos_id`, `context`,
  `logits`, `generate_ids`, and `generate`.
"""
from __future__ import annotations

import bisect
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_ID = 128000
EOS_ID = 128001
EOT_ID = 128009

CONFIG = dict(
    vocab=128256,
    hidden=512,
    inter=1792,
    layers=6,
    heads=8,
    kv_heads=8,
    head_dim=64,
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3 = None


def _fast_kernels_enabled(use_fast_kernels: bool | None = None) -> bool:
    if use_fast_kernels is not None:
        return bool(use_fast_kernels)
    return os.environ.get("SWE_PRETRAIN_NO_FAST_KERNELS", "0") != "1"


def _get_fa3():
    global _FA3
    if _FA3 is None:
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel

            _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            _FA3 = False
    return _FA3 or None


def _can_use_fa3(device: torch.device, use_fast_kernels: bool = True) -> bool:
    if not use_fast_kernels or device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(device)[0] < 9:
        return False
    return _get_fa3() is not None


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rope_tables(T: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32 [S+1], max_len int): new document at window start and after EOS."""
    B, T = ids_2d.shape
    if B * T == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def _sdpa_varlen(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Plain PyTorch per-document causal SDPA matching varlen FlashAttention."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    enable_gqa = q.shape[1] != k.shape[1]
    compute_dt = q.dtype if (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else torch.float32
    cu = cu_seqlens.tolist()
    outs = []
    for a, b in zip(cu[:-1], cu[1:]):
        if b <= a:
            continue
        qt = q[a:b].to(compute_dt).transpose(0, 1).unsqueeze(0)
        kt = k[a:b].to(compute_dt).transpose(0, 1).unsqueeze(0)
        vt = v[a:b].to(compute_dt).transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=enable_gqa)
        outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


def block_pre(x, ln, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float):
    N = x.shape[0]
    dt = x.dtype
    h = rms_norm(x, ln, eps).to(dt)
    q = F.linear(h, wq.to(dt)).view(N, H, hd)
    k = F.linear(h, wk.to(dt)).view(N, KV, hd)
    v = F.linear(h, wv.to(dt)).view(N, KV, hd)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return q, k, v


def block_post(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float):
    N = x.shape[0]
    dt = x.dtype
    a = F.linear(o.reshape(N, -1), wo.to(dt))
    x = x + rms_norm(a, ln_pa, eps)
    h = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))
    return x + rms_norm(m, ln_pm, eps)


class Block(nn.Module):
    def __init__(self, c: dict):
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

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen, use_fa3: bool = False):
        q, k, v = block_pre(
            x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, cos, sin, self.H, self.KV, self.hd, self.eps,
        )
        if use_fa3:
            o = _get_fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _sdpa_varlen(q, k, v, cu_seqlens)
        return block_post(
            x, o, self.o_proj.weight, self.post_attn_layernorm, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, self.post_mlp_layernorm, self.eps,
        )


class Qwen3(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        self.embed = nn.Embedding(self.c["vocab"], self.c["hidden"])
        self.layers = nn.ModuleList([Block(self.c) for _ in range(self.c["layers"])])
        self.norm = nn.Parameter(torch.ones(self.c["hidden"]))
        self.lm_head = nn.Linear(self.c["hidden"], self.c["vocab"], bias=False)

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        return {
            "total": total,
            "non_embedding": total - emb - head,
            "embedding": emb,
            "lm_head": head,
        }

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen, use_fa3: bool = False):
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        x = self.embed(ids).to(act_dt)
        for blk in self.layers:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen, use_fa3=use_fa3)
        return rms_norm(x, self.norm, self.c["eps"])


class _KVCache:
    def __init__(self, cap: int, kv_heads: int, head_dim: int, layers: int, dtype: torch.dtype, device: torch.device):
        self.cap = int(cap)
        self.K = [torch.zeros((self.cap, kv_heads, head_dim), dtype=dtype, device=device) for _ in range(layers)]
        self.V = [torch.zeros((self.cap, kv_heads, head_dim), dtype=dtype, device=device) for _ in range(layers)]
        self.ids: list[int] = []
        self.eos_pos: list[int] = []

    @property
    def T(self) -> int:
        return len(self.ids)

    def doc_start_next(self) -> int:
        return (self.eos_pos[-1] + 1) if self.eos_pos else 0


class _IncrementalDecoder:
    """KV-cached autoregressive decoder matching whole-window forward logits."""

    def __init__(self, M: "_M", min_rows: int = 256, down_rows: int = 128):
        self.M = M
        self.model = M.model
        c = self.model.c
        self.dev = M.device
        self.cuda = self.dev.type == "cuda"
        self.use_fa3 = M.use_fa3
        self.dt = torch.bfloat16 if self.cuda else torch.float32
        self.eos = EOS_ID
        self.cap = int(M.context)
        self.down_rows = int(down_rows) if self.cuda else 0
        self.min_rows = max(1, int(min_rows)) if self.cuda else 1
        self.eps = float(c["eps"])
        self.H = int(c["heads"])
        self.KV = int(c["kv_heads"])
        self.hd = int(c["head_dim"])
        self.sm_scale = self.hd ** -0.5
        self.L = len(self.model.layers)
        self._fa3_fwd = _get_fa3().flash_attn_interface._flash_attn_forward if self.use_fa3 else None

        dt = self.dt
        self.w = []
        with torch.no_grad():
            self.embed_w = self.model.embed.weight.detach().to(dt)
            for blk in self.model.layers:
                self.w.append(
                    dict(
                        ln_in=blk.input_layernorm,
                        qn=blk.q_norm,
                        kn=blk.k_norm,
                        ln_pa=blk.post_attn_layernorm,
                        ln_pre_mlp=blk.post_attention_layernorm,
                        ln_pm=blk.post_mlp_layernorm,
                        wq=blk.q_proj.weight.detach().to(dt),
                        wk=blk.k_proj.weight.detach().to(dt),
                        wv=blk.v_proj.weight.detach().to(dt),
                        wo=blk.o_proj.weight.detach().to(dt),
                        wg=blk.gate_proj.weight.detach().to(dt),
                        wu=blk.up_proj.weight.detach().to(dt),
                        wd=blk.down_proj.weight.detach().to(dt),
                    )
                )
            self.W_head = self.model.lm_head.weight.detach().to(dt)
            self.W_head_t = self.W_head.t()
            self.lin_pad, self.head_pad = self._calibrate_gemm_pads()

        self.headroom = max(64, self.min_rows) + 32
        tot_rope = self.cap + self.headroom + 64
        rc, rs = rope_tables(tot_rope, self.hd, c["rope_theta"], self.dev)
        ctx0 = M._rope[0].shape[0]
        rc[:ctx0].copy_(M._rope[0])
        rs[:ctx0].copy_(M._rope[1])
        self.rope_cos, self.rope_sin = rc, rs
        self._cu_q2 = torch.tensor([0, 2], dtype=torch.int32, device=self.dev) if self.use_fa3 else None

    def _calibrate_gemm_pads(self):
        if not self.cuda:
            return {}, 0
        lin_pad = {}
        BIG = 16384
        g = torch.Generator(device=self.dev).manual_seed(0)
        xs = {}

        def get_x(K):
            if K not in xs:
                xs[K] = torch.randn((BIG, K), generator=g, device=self.dev, dtype=self.dt)
            return xs[K]

        def min_exact_pad(W, start_m):
            N_out, K = W.shape
            if 1 < N_out < 64 and (N_out % 8) != 0:
                start_m = max(start_m, 4096)
            x = get_x(K)
            ref16 = F.linear(x, W)
            ref4 = F.linear(x[:4096], W)
            cands = [m for m in (start_m, 128, 256, 512, 1024, 2048, 4096) if m >= start_m]
            seen = set()
            for m in cands:
                if m in seen:
                    continue
                seen.add(m)
                n_16 = max(1, min(8, BIG // m))
                ok = True
                for s in range(n_16):
                    lo, hi = s * m, (s + 1) * m
                    ym = F.linear(x[lo:hi], W)
                    if not torch.equal(ym, ref16[lo:hi]) or (hi <= 4096 and not torch.equal(ym, ref4[lo:hi])):
                        ok = False
                        break
                if ok:
                    for n_sub in (1, min(13, m), min(25, m)):
                        xp = x.new_zeros((m, K))
                        xp[:n_sub] = x[:n_sub]
                        yp = F.linear(xp, W)[:n_sub]
                        if not (torch.equal(yp, ref16[:n_sub]) and torch.equal(yp, ref4[:n_sub])):
                            ok = False
                            break
                if ok:
                    return m
            return 4096

        if self.down_rows > 0 and self.w:
            wd = self.w[0]["wd"]
            sh_d = (wd.shape[1], wd.shape[0])
            lin_pad[sh_d] = max(self.down_rows, min_exact_pad(wd, max(self.down_rows, self.min_rows)))

        if self.min_rows <= 1:
            return lin_pad, 0

        if self.w:
            for k_nm in ("wq", "wk", "wv", "wo", "wg", "wu"):
                W = self.w[0][k_nm]
                sh = (W.shape[1], W.shape[0])
                if sh not in lin_pad:
                    m = min_exact_pad(W, self.min_rows)
                    if m > self.min_rows:
                        lin_pad[sh] = m

        K_h = self.W_head.shape[1]
        xh = get_x(K_h)[:4096]
        ref_head4 = (xh @ self.W_head_t).float()
        head_pad = self.min_rows
        for m in [c for c in (self.min_rows, 128, 256, 512, 1024, 2048, 4096) if c >= self.min_rows]:
            ok = True
            for s in range(min(4, 4096 // m)):
                lo, hi = s * m, (s + 1) * m
                if not torch.equal((xh[lo:hi] @ self.W_head_t).float(), ref_head4[lo:hi]):
                    ok = False
                    break
            if ok:
                for n_sub in (1, min(13, m), min(25, m)):
                    xp = xh.new_zeros((m, K_h))
                    xp[:n_sub] = xh[:n_sub]
                    if not torch.equal((xp @ self.W_head_t).float()[:n_sub], ref_head4[:n_sub]):
                        ok = False
                        break
            if ok:
                head_pad = m
                break
        return lin_pad, head_pad

    def new_cache(self) -> _KVCache:
        return _KVCache(self.cap + self.headroom, self.KV, self.hd, self.L, self.dt, self.dev)

    def _lin(self, x, W, pad_step: bool = False):
        if pad_step:
            pm = self.lin_pad.get((W.shape[1], W.shape[0]), 0)
            N = x.shape[0]
            if pm > N:
                xp = x.new_zeros((pm, x.shape[1]))
                xp[:N] = x
                return F.linear(xp, W)[:N]
        return F.linear(x, W)

    def _pre(self, li: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pad_step: bool = False):
        w = self.w[li]
        N = x.shape[0]
        h = rms_norm(x, w["ln_in"], self.eps).to(self.dt)
        q = self._lin(h, w["wq"], pad_step).view(N, self.H, self.hd)
        k = self._lin(h, w["wk"], pad_step).view(N, self.KV, self.hd)
        v = self._lin(h, w["wv"], pad_step).view(N, self.KV, self.hd)
        q = apply_rope(rms_norm(q, w["qn"], self.eps), cos, sin)
        k = apply_rope(rms_norm(k, w["kn"], self.eps), cos, sin)
        return q, k, v

    def _post(self, li: int, x: torch.Tensor, o: torch.Tensor, pad_down: bool = False):
        w = self.w[li]
        N = x.shape[0]
        a = self._lin(o.reshape(N, -1), w["wo"], pad_down)
        x = x + rms_norm(a, w["ln_pa"], self.eps)
        h = rms_norm(x, w["ln_pre_mlp"], self.eps)
        act = F.silu(self._lin(h, w["wg"], pad_down)) * self._lin(h, w["wu"], pad_down)
        if pad_down:
            wd = w["wd"]
            pm = max(self.down_rows, self.lin_pad.get((wd.shape[1], wd.shape[0]), 0))
            if N < pm:
                xp = act.new_zeros((pm, act.shape[1]))
                xp[:N] = act
                m = F.linear(xp, wd)[:N]
            else:
                m = F.linear(act, wd)
        else:
            m = F.linear(act, w["wd"])
        return x + rms_norm(m, w["ln_pm"], self.eps)

    def head(self, h: torch.Tensor, pad_step: bool = False) -> torch.Tensor:
        Wt = self.W_head_t
        N = h.shape[0]
        if pad_step and self.head_pad > N:
            hp = h.new_zeros((self.head_pad, h.shape[1]))
            hp[:N] = h
            return (hp @ Wt).float()[:N]
        if N <= 4096:
            return (h @ Wt).float()
        out = torch.empty((N, Wt.shape[1]), dtype=torch.float32, device=h.device)
        for i in range(0, N, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ Wt).float()
        return out

    def _attn_decode(self, q, Kc, Vc, cu_q, cu_k, nq: int, max_k: int, ds0: int, k_end: int):
        if self.use_fa3:
            if nq == 1:
                qf = torch.cat([q, q], dim=0)
                o = self._fa3_fwd(
                    qf, Kc, Vc, None, None, None, None, self._cu_q2, cu_k, None, None, None, 2, max_k,
                    None, None, None, None, None, None, None, None, None, self.sm_scale,
                    causal=True, window_size_left=-1, window_size_right=-1, attention_chunk=0,
                    softcap=0.0, num_splits=1, pack_gqa=None, sm_margin=0,
                )[0]
                return o[1:]
            return self._fa3_fwd(
                q, Kc, Vc, None, None, None, None, cu_q, cu_k, None, None, None, nq, max_k,
                None, None, None, None, None, None, None, None, None, self.sm_scale,
                causal=True, window_size_left=-1, window_size_right=-1, attention_chunk=0,
                softcap=0.0, num_splits=1, pack_gqa=None, sm_margin=0,
            )[0]
        lk = k_end - ds0
        compute_dt = q.dtype if (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else torch.float32
        qt = q.to(compute_dt).transpose(0, 1).unsqueeze(0)
        kt = Kc[ds0:k_end].to(compute_dt).transpose(0, 1).unsqueeze(0)
        vt = Vc[ds0:k_end].to(compute_dt).transpose(0, 1).unsqueeze(0)
        iq = torch.arange(nq, device=q.device)[:, None]
        ik = torch.arange(lk, device=q.device)[None, :]
        mask = ik <= (iq + (lk - nq))
        o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, enable_gqa=(self.H != self.KV))
        return o.squeeze(0).transpose(0, 1).to(q.dtype)

    @torch.inference_mode()
    def prefill(self, ids: list[int], cache: _KVCache | None = None) -> tuple[_KVCache, torch.Tensor]:
        ids = [int(t) for t in ids]
        N = len(ids)
        assert 0 < N <= self.cap
        cache = cache if cache is not None else self.new_cache()
        cache.ids, cache.eos_pos = [], []
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
        cu, mx = doc_boundaries(ids_t[None])
        cos, sin = self.rope_cos[:N], self.rope_sin[:N]
        x = F.embedding(ids_t, self.embed_w)
        fa = _get_fa3() if self.use_fa3 else None
        for li in range(self.L):
            q, k, v = self._pre(li, x, cos, sin, pad_step=False)
            cache.K[li][:N] = k
            cache.V[li][:N] = v
            if self.use_fa3:
                o = fa.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True)
                if isinstance(o, tuple):
                    o = o[0]
            else:
                o = _sdpa_varlen(q, k, v, cu)
            x = self._post(li, x, o, pad_down=False)
        h = rms_norm(x, self.model.norm, self.eps)
        cache.ids = ids
        cache.eos_pos = [i for i, t in enumerate(ids) if t == self.eos]
        last_logits = self.head(h[-1:], pad_step=True)[0]
        return cache, last_logits

    @torch.inference_mode()
    def step_one(self, cache: _KVCache, token_id: int) -> torch.Tensor:
        T = cache.T
        nb = max(1, self.min_rows)
        assert T + nb <= cache.cap
        ds0 = cache.doc_start_next()
        ids_t = torch.zeros(nb, dtype=torch.long, device=self.dev)
        ids_t[0] = int(token_id)
        cos = self.rope_cos[T:T + nb]
        sin = self.rope_sin[T:T + nb]
        cu_q = torch.tensor([0, nb], dtype=torch.int32, device=self.dev) if self.use_fa3 else None
        cu_k = torch.tensor([ds0, T + nb], dtype=torch.int32, device=self.dev) if self.use_fa3 else None
        max_k = T + nb - ds0
        x = F.embedding(ids_t, self.embed_w)
        for li in range(self.L):
            q, k, v = self._pre(li, x, cos, sin, pad_step=True)
            Kc, Vc = cache.K[li], cache.V[li]
            Kc[T:T + nb] = k
            Vc[T:T + nb] = v
            o = self._attn_decode(q, Kc, Vc, cu_q, cu_k, nb, max_k, ds0=ds0, k_end=T + nb)
            x = self._post(li, x, o, pad_down=True)
        h = rms_norm(x, self.model.norm, self.eps)
        cache.ids.append(int(token_id))
        if int(token_id) == self.eos:
            cache.eos_pos.append(T)
        return self.head(h[:1], pad_step=True)[0]


class _M:
    """SWE-PreTrain scoring and inference model wrapper for the dense baseline ladder."""

    def __init__(self, model: Qwen3, tok, device: torch.device, context: int, use_fast_kernels: bool = True):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = EOS_ID
        self.eot_id = EOT_ID
        self.endcall_id = None
        self.context = int(context)
        self.use_fa3 = _can_use_fa3(self.device, use_fast_kernels)
        self._rope = rope_tables(self.context, model.c["head_dim"], model.c["rope_theta"], self.device)
        self._decoder: _IncrementalDecoder | None = None
        self._gt_ids: frozenset[int] | None = None

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids) -> str:
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids)
        cos = self._rope[0][:T].repeat(B, 1)
        sin = self._rope[1][:T].repeat(B, 1)
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx, use_fa3=self.use_fa3)
        W = self.model.lm_head.weight.to(h.dtype)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        stop_tokens: set[int] | None = None,
        stop_on_tool_call: bool = True,
        rng: torch.Generator | None = None,
    ) -> list[int]:
        ids = [int(x) for x in prompt_ids]
        if max_new_tokens <= 0 or not ids or len(ids) >= self.context:
            return []
        if self._decoder is None:
            self._decoder = _IncrementalDecoder(self)
        if stop_tokens is None:
            stop_set = {self.eot_id, self.eos_id}
        else:
            stop_set = {int(t) for t in stop_tokens}
        if stop_on_tool_call and self._gt_ids is None:
            vocab_n = int(self.model.c["vocab"])
            self._gt_ids = frozenset(
                tid for tid in range(vocab_n) if ">" in self.tok.decode([tid], skip_special_tokens=False)
            )
        gen = rng or torch.Generator(device="cpu").manual_seed(0)
        if len(ids) > 1:
            cache, _ = self._decoder.prefill(ids[:-1])
            lg = self._decoder.step_one(cache, ids[-1])
        else:
            cache = self._decoder.new_cache()
            lg = self._decoder.step_one(cache, ids[0])
        out: list[int] = []
        while len(out) < max_new_tokens and (len(ids) + len(out)) < self.context:
            if temperature <= 0.0:
                nxt = int(lg.argmax())
            else:
                probs = torch.softmax(lg / float(temperature), dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=gen))
            out.append(nxt)
            if nxt in stop_set:
                break
            if stop_on_tool_call and self._gt_ids is not None and nxt in self._gt_ids:
                if "</tool_call>" in self.detokenize(out[-12:]):
                    break
            if len(out) >= max_new_tokens or (len(ids) + len(out)) >= self.context:
                break
            lg = self._decoder.step_one(cache, nxt)
        return out

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        stop_tokens: set[int] | None = None,
        stop_on_tool_call: bool = True,
        strip_stop: bool = True,
        rng: torch.Generator | None = None,
    ) -> str:
        prompt_ids = self.tokenize(prompt)
        out_ids = self.generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_tokens=stop_tokens,
            stop_on_tool_call=stop_on_tool_call,
            rng=rng,
        )
        if strip_stop and out_ids and out_ids[-1] in (self.eot_id, self.eos_id):
            out_ids = out_ids[:-1]
        text = self.detokenize(out_ids)
        if stop_on_tool_call and "</tool_call>" in text:
            text = text[:text.index("</tool_call>") + len("</tool_call>")]
        return text


def load(out_dir: str, device="cuda", use_fast_kernels: bool | None = None) -> _M:
    from tokenizers import Tokenizer

    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with torch.device("meta"):
        model = Qwen3(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    for p in model.parameters():
        p.requires_grad_(False)
        if not bool(torch.isfinite(p).all()):
            raise ValueError(f"Non-finite parameter tensor detected when loading {out_dir}")
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    fast = _fast_kernels_enabled(use_fast_kernels)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), use_fast_kernels=fast)
