"""Inference-only single-pass Inkling 2 Mini ladder (SWE-PreTrain swarm recipe: 22.8M, 103M, 341M, 905M).

Architecture:
  - Lossless byte-level BPE tokenizer (`CopyTikTok` with `SystemBodyMacro`, V = 32,768, context = 32,768).
  - Token embedding + RMSNorm + `<eos>`-isolated SmearGate -> L single-pass Inkling 2 Mini blocks ->
    Block Attention Residuals + final RMSNorm -> untied linear LM head (with compile-away DualSurface folded into
    `embed.weight` and `lm_head.weight`).
  - 5:1 sliding/full hybrid attention (`full_attn_every = 6`, `full_attn_offset = 3`, `sliding_window_size = 1,024`,
    `rel_extent = 1,024`, `d_rel = 16`) with per-head attention sinks, relative-lag projections, L2-clipped Q/K/rel,
    4-tap causal short convolutions (`static_sconv` and `dynamic_sconv`), SublayerScale(2.0, 0.5), Block Attention
    Residuals (`block_size = 3`), and softcapped SwiGLU MLP (`gate_cap = 4.0`, `up_cap = 25.0`).
  - Plain PyTorch implementation (chunked query attention so 32K windows run without O(N^2) memory blowup) with
    optional forward-only Triton + FlashAttention-3 kernels on CUDA GPUs. Set `SWE_PRETRAIN_NO_FAST_KERNELS=1` to
    force the plain PyTorch path.

Scoring and inference interface:
  `load(out_dir, device="cuda") -> M` with `tokenize`, `detokenize`, `token_offsets`, `bos_id`, `context`,
  `logits`, `generate_ids`, and `generate`.
"""
from __future__ import annotations

import base64
import bisect
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

BOS_ID = 32754
EOS_ID = 32755
EOT_ID = 32758
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_MAX_FUSED_BLOCKS = 12
_FWD_TILE = (64, 64, 8, 2)
_SCONV_CFG = (16, 64, 4, 2)
_FA3 = None

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    eot_id=EOT_ID,
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    full_attn_every=6,
    full_attn_offset=3,
    use_split_band=True,
    use_smear=True,
    indep_head=True,
    sublayer_scale=True,
)


def _fast_kernels_enabled(use_fast_kernels: bool | None = None) -> bool:
    if use_fast_kernels is not None:
        return bool(use_fast_kernels)
    return os.environ.get("SWE_PRETRAIN_NO_FAST_KERNELS", "0") != "1"


def _fa3_iface():
    global _FA3
    if _FA3 is None:
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel

            _FA3 = get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface
        except Exception:
            _FA3 = False
    return _FA3 or None


def _far_backend(qf: torch.Tensor, use_fast_kernels: bool = True):
    if not use_fast_kernels or not qf.is_cuda:
        return None
    if torch.cuda.get_device_capability(qf.device)[0] < 9:
        return None
    if qf.dtype not in (torch.bfloat16, torch.float16) or qf.shape[-1] not in (64, 96, 128, 192, 256):
        return None
    return _fa3_iface()


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        ps = [None] * self.vocab_size
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_piece = b.decode("utf-8")
                ps[idx] = s_piece
                char_len[idx] = len(s_piece)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.ps = ps
        self.char_len = char_len

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list[int]:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def decode(self, ids) -> str:
        ps = self.ps
        try:
            return "".join(ps[int(i)] for i in ids)
        except TypeError:
            pb = self.pb
            return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out: list[tuple[int, int] | None] = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out  # type: ignore[return-value]

    @classmethod
    def load(cls, path: str) -> "CopyTikTok":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def static_sconv_ref(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def block_attn_res_ref(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def inkling_attn_chunked_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    q_chunk: int = 512,
) -> torch.Tensor:
    """Chunked plain-PyTorch FP32 reference attention (handles 32K windows in O(q_chunk * N) memory)."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    P = rel_proj_w.float()
    out = torch.empty_like(q)
    for q0 in range(0, N, q_chunk):
        q1 = min(N, q0 + q_chunk)
        nq = q1 - q0
        ds_q = doc_start[q0:q1]
        k0 = int(ds_q.min().item())
        if is_sliding:
            k0 = max(k0, q0 - window + 1)
        k0 = max(0, min(k0, q1))
        k1 = q1
        lk = k1 - k0
        qf = q[q0:q1].float().view(nq, KV, rep, hd)
        kf = k[k0:k1].float()
        vf = v[k0:k1].float()
        scores = torch.einsum("qkrd,lkd->qkrl", qf, kf).reshape(nq, H, lk) * scale
        q_idx = torch.arange(q0, q1, device=q.device, dtype=torch.int32)[:, None]
        k_idx = torch.arange(k0, k1, device=q.device, dtype=torch.int32)[None, :]
        lag = q_idx - k_idx
        rl = F.linear(rel_states[q0:q1].float(), P)
        gather_idx = lag.clamp(0, rel_ext - 1)[:, None, :].expand(nq, H, lk)
        bias = rl.gather(2, gather_idx).masked_fill((lag[:, None, :] < 0) | (lag[:, None, :] >= rel_ext), 0.0)
        valid = (lag >= 0) & (k_idx >= ds_q[:, None])
        if is_sliding:
            valid = valid & (lag < window)
        scores = (scores + bias).masked_fill(~valid[:, None, :], float("-inf"))
        sk = sinks[q0:q1].float()
        m = torch.maximum(scores.amax(dim=-1), sk)
        p = torch.exp(scores - m[..., None])
        denom = p.sum(dim=-1) + torch.exp(sk - m)
        acc = torch.einsum("qkrl,lkd->qkrd", p.view(nq, KV, rep, lk), vf).reshape(nq, H, hd)
        out[q0:q1] = (acc / denom[..., None]).to(q.dtype)
    return out


# ----------------------------------------------------------------------------- Optional Forward-Only Triton Kernels
if _HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt5,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        xf0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        y = xf0 * w0[None, :]

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        out = (y + xf0) * inv_sqrt5
        tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out.to(OUT_ptr.dtype.element_ty), mask=mc2)

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr,
        stride_xn, stride_yn,
        N, D: tl.constexpr, eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
                y = (x * rstd) * w if HAS_WEIGHT else (x * rstd)
                tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)

    @triton.jit
    def _ar1_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        Y_ptr,
        stride_pn, stride_bn, stride_yn,
        N, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                lp = tl.sum(vp * q, axis=0)
                m_max = lp
                b_off = row * stride_bn + offs_d
                if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0 = tl.sum(b0 * q, axis=0); m_max = tl.maximum(m_max, l0)
                if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1 = tl.sum(b1 * q, axis=0); m_max = tl.maximum(m_max, l1)
                if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2 = tl.sum(b2 * q, axis=0); m_max = tl.maximum(m_max, l2)
                if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3 = tl.sum(b3 * q, axis=0); m_max = tl.maximum(m_max, l3)
                if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4 = tl.sum(b4 * q, axis=0); m_max = tl.maximum(m_max, l4)
                if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5 = tl.sum(b5 * q, axis=0); m_max = tl.maximum(m_max, l5)
                if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6 = tl.sum(b6 * q, axis=0); m_max = tl.maximum(m_max, l6)
                if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7 = tl.sum(b7 * q, axis=0); m_max = tl.maximum(m_max, l7)
                if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8 = tl.sum(b8 * q, axis=0); m_max = tl.maximum(m_max, l8)
                if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9 = tl.sum(b9 * q, axis=0); m_max = tl.maximum(m_max, l9)
                if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10 = tl.sum(b10 * q, axis=0); m_max = tl.maximum(m_max, l10)
                if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11 = tl.sum(b11 * q, axis=0); m_max = tl.maximum(m_max, l11)
                ep = tl.exp(lp - m_max)
                denom = ep
                if NB > 0: e0 = tl.exp(l0 - m_max); denom += e0
                if NB > 1: e1 = tl.exp(l1 - m_max); denom += e1
                if NB > 2: e2 = tl.exp(l2 - m_max); denom += e2
                if NB > 3: e3 = tl.exp(l3 - m_max); denom += e3
                if NB > 4: e4 = tl.exp(l4 - m_max); denom += e4
                if NB > 5: e5 = tl.exp(l5 - m_max); denom += e5
                if NB > 6: e6 = tl.exp(l6 - m_max); denom += e6
                if NB > 7: e7 = tl.exp(l7 - m_max); denom += e7
                if NB > 8: e8 = tl.exp(l8 - m_max); denom += e8
                if NB > 9: e9 = tl.exp(l9 - m_max); denom += e9
                if NB > 10: e10 = tl.exp(l10 - m_max); denom += e10
                if NB > 11: e11 = tl.exp(l11 - m_max); denom += e11
                inv_den = 1.0 / denom
                out = (ep * inv_den) * vp
                if NB > 0: out += (e0 * inv_den) * b0
                if NB > 1: out += (e1 * inv_den) * b1
                if NB > 2: out += (e2 * inv_den) * b2
                if NB > 3: out += (e3 * inv_den) * b3
                if NB > 4: out += (e4 * inv_den) * b4
                if NB > 5: out += (e5 * inv_den) * b5
                if NB > 6: out += (e6 * inv_den) * b6
                if NB > 7: out += (e7 * inv_den) * b7
                if NB > 8: out += (e8 * inv_den) * b8
                if NB > 9: out += (e9 * inv_den) * b9
                if NB > 10: out += (e10 * inv_den) * b10
                if NB > 11: out += (e11 * inv_den) * b11
                y_off = row * stride_yn + offs_d
                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    tl.store(Y_ptr + y_off, (out * rstd_m) * ln_w, mask=mask_d)
                else:
                    tl.store(Y_ptr + y_off, out, mask=mask_d)

    @triton.jit
    def _ar_nq_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        Y_ptr,
        stride_pn, stride_bn, stride_yq, stride_yn,
        N, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_q = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        q = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        row0 = pid_r * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                lp = tl.sum(vp * q, axis=0)
                m_max = lp
                b_off = row * stride_bn + offs_d
                if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0 = tl.sum(b0 * q, axis=0); m_max = tl.maximum(m_max, l0)
                if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1 = tl.sum(b1 * q, axis=0); m_max = tl.maximum(m_max, l1)
                if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2 = tl.sum(b2 * q, axis=0); m_max = tl.maximum(m_max, l2)
                if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3 = tl.sum(b3 * q, axis=0); m_max = tl.maximum(m_max, l3)
                if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4 = tl.sum(b4 * q, axis=0); m_max = tl.maximum(m_max, l4)
                if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5 = tl.sum(b5 * q, axis=0); m_max = tl.maximum(m_max, l5)
                if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6 = tl.sum(b6 * q, axis=0); m_max = tl.maximum(m_max, l6)
                if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7 = tl.sum(b7 * q, axis=0); m_max = tl.maximum(m_max, l7)
                if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8 = tl.sum(b8 * q, axis=0); m_max = tl.maximum(m_max, l8)
                if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9 = tl.sum(b9 * q, axis=0); m_max = tl.maximum(m_max, l9)
                if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10 = tl.sum(b10 * q, axis=0); m_max = tl.maximum(m_max, l10)
                if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11 = tl.sum(b11 * q, axis=0); m_max = tl.maximum(m_max, l11)
                ep = tl.exp(lp - m_max)
                denom = ep
                if NB > 0: e0 = tl.exp(l0 - m_max); denom += e0
                if NB > 1: e1 = tl.exp(l1 - m_max); denom += e1
                if NB > 2: e2 = tl.exp(l2 - m_max); denom += e2
                if NB > 3: e3 = tl.exp(l3 - m_max); denom += e3
                if NB > 4: e4 = tl.exp(l4 - m_max); denom += e4
                if NB > 5: e5 = tl.exp(l5 - m_max); denom += e5
                if NB > 6: e6 = tl.exp(l6 - m_max); denom += e6
                if NB > 7: e7 = tl.exp(l7 - m_max); denom += e7
                if NB > 8: e8 = tl.exp(l8 - m_max); denom += e8
                if NB > 9: e9 = tl.exp(l9 - m_max); denom += e9
                if NB > 10: e10 = tl.exp(l10 - m_max); denom += e10
                if NB > 11: e11 = tl.exp(l11 - m_max); denom += e11
                inv_den = 1.0 / denom
                out = (ep * inv_den) * vp
                if NB > 0: out += (e0 * inv_den) * b0
                if NB > 1: out += (e1 * inv_den) * b1
                if NB > 2: out += (e2 * inv_den) * b2
                if NB > 3: out += (e3 * inv_den) * b3
                if NB > 4: out += (e4 * inv_den) * b4
                if NB > 5: out += (e5 * inv_den) * b5
                if NB > 6: out += (e6 * inv_den) * b6
                if NB > 7: out += (e7 * inv_den) * b7
                if NB > 8: out += (e8 * inv_den) * b8
                if NB > 9: out += (e9 * inv_den) * b9
                if NB > 10: out += (e10 * inv_den) * b10
                if NB > 11: out += (e11 * inv_den) * b11
                y_off = pid_q * stride_yq + row * stride_yn + offs_d
                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    tl.store(Y_ptr + y_off, (out * rstd_m) * ln_w, mask=mask_d)
                else:
                    tl.store(Y_ptr + y_off, out, mask=mask_d)

    @triton.jit
    def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1)

    @triton.jit
    def _band_fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :], mask=mask_m[:, None], other=0.0)
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if n0 + BN > m0 - REL + 1:
                qk = qk + _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype), mask=mask_m[:, None])
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _band_decode_kernel(
        Q, K, V, R, P, SINK, DS, POS0, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, NQ, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr,
        B_WIN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        pos0 = tl.load(POS0).to(tl.int32)
        m0 = (pos0 // BM + pid_m) * BM
        if m0 >= pos0 + NQ:
            return
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        loc = offs_m - pos0
        mask_m = (loc >= 0) & (loc < NQ)
        ds_m = tl.load(DS + loc, mask=mask_m, other=2147483647)
        q = tl.load(Q + loc[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + loc[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :], mask=mask_m[:, None], other=0.0)
        m_i = tl.load(SINK + loc.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.maximum(pos0 - (B_WIN - 1), 0) // BN * BN
        hi = tl.minimum(pos0 + NQ, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0) & (dist < B_WIN)
            if n0 + BN > m0 - REL + 1:
                bias = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(OUT + loc[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype), mask=mask_m[:, None])
        tl.store(LSE + loc.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)


def _use_triton_op(x: torch.Tensor, use_fast_kernels: bool = True, nb: int = 0, check_d: bool = False) -> bool:
    if not (use_fast_kernels and _HAS_TRITON and x.is_cuda):
        return False
    if nb > _MAX_FUSED_BLOCKS:
        return False
    if check_d and x.shape[-1] > 2048:
        return False
    return True


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, use_fast_kernels: bool = True):
    if not _use_triton_op(x, use_fast_kernels) or x.shape[0] == 0:
        return static_sconv_ref(x, w3, same1, same2, same3)
    xc = x if x.stride(-1) == 1 else x.contiguous()
    N, C = xc.shape
    wf = w3.squeeze(1).contiguous()
    s1 = same1.contiguous() if N > 1 else xc
    s2 = same2.contiguous() if N > 2 else xc
    s3 = same3.contiguous() if N > 3 else xc
    out = torch.empty((N, C), dtype=xc.dtype, device=xc.device)
    bn, bc, nw, nst = _SCONV_CFG
    _static_sconv_fwd_kernel[(triton.cdiv(N, bn), triton.cdiv(C, bc))](
        xc, wf, s1, s2, s3, out,
        xc.stride(0), s1.stride(0) if N > 1 else 0, s2.stride(0) if N > 2 else 0, s3.stride(0) if N > 3 else 0, out.stride(0),
        N, C, _INV_SQRT5, BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=nst,
    )
    return out


def _pick_block_d(D: int) -> int:
    return max(triton.next_power_of_2(D), 128)


def _pick_warps(bd: int) -> int:
    return 8 if bd >= 512 else 4


def _rows_per_cta(N: int, bd: int, nb: int, nq: int = 1) -> int:
    if N < 512:
        return 1
    if bd > 1024 or nq > 1 or nb > 8:
        return 4
    return 8


def _pad_block_ptrs(blocks: list[torch.Tensor], dummy: torch.Tensor):
    nb = len(blocks)
    return tuple(blocks[i] if i < nb else dummy for i in range(_MAX_FUSED_BLOCKS))


def _triton_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    xc = x.contiguous()
    N, D = xc.shape
    has_w = weight is not None
    wc = weight.contiguous() if has_w else xc
    y = torch.empty((N, D), device=xc.device, dtype=out_dtype)
    bd = _pick_block_d(D)
    rows = _rows_per_cta(N, bd, 0, 1)
    _rms_norm_fwd_kernel[(triton.cdiv(N, rows),)](
        xc, wc, y, xc.stride(0), y.stride(0), N, D, float(eps),
        HAS_WEIGHT=has_w, BLOCK_D=bd, ROWS_PER_CTA=rows, num_warps=_pick_warps(bd),
    )
    return y


def unweighted_rms_norm_out(x: torch.Tensor, eps: float, out_dtype: torch.dtype, use_fast_kernels: bool = True) -> torch.Tensor:
    if _use_triton_op(x, use_fast_kernels, 0, check_d=True) and x.ndim == 2:
        return _triton_rms_norm(x, None, eps, out_dtype)
    return unweighted_rms_norm_f32(x, eps).to(out_dtype)


def block_attn_res_rms_norm(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor | None,
    ln_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    use_fast_kernels: bool = True,
) -> torch.Tensor:
    nb = len(normed_blocks)
    if query is None:
        if _use_triton_op(partial, use_fast_kernels, 0, check_d=True) and partial.ndim == 2:
            return _triton_rms_norm(partial, ln_weight, eps, out_dtype)
        return rms_norm_f32(partial, ln_weight, eps).to(out_dtype)
    if _use_triton_op(partial, use_fast_kernels, nb, check_d=True):
        pc = partial.contiguous()
        qc = query.contiguous()
        wc = ln_weight.contiguous()
        bl = [b.contiguous() for b in normed_blocks]
        N, D = pc.shape
        y = torch.empty((N, D), device=pc.device, dtype=out_dtype)
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 1)
        b_ptrs = _pad_block_ptrs(bl, pc)
        stride_bn = bl[0].stride(0) if nb > 0 else D
        _ar1_fwd_kernel[(triton.cdiv(N, rows),)](
            pc, qc, wc, *b_ptrs, y,
            pc.stride(0), stride_bn, y.stride(0),
            N, D, D ** -0.5, float(eps),
            NB=nb, FUSE_LN=True, BLOCK_D=bd, ROWS_PER_CTA=rows, num_warps=_pick_warps(bd),
        )
        return y
    h = block_attn_res_ref(normed_blocks, partial, query, eps)
    return rms_norm_f32(h, ln_weight, eps).to(out_dtype)


def block_attn_res_rms_norm_3way(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query_3: torch.Tensor | None,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    v_ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    use_fast_kernels: bool = True,
):
    nb = len(normed_blocks)
    if query_3 is None:
        if _use_triton_op(partial, use_fast_kernels, 0, check_d=True) and partial.ndim == 2:
            return (
                _triton_rms_norm(partial, q_ln_w, eps, out_dtype),
                _triton_rms_norm(partial, k_ln_w, eps, out_dtype),
                _triton_rms_norm(partial, v_ln_w, eps, out_dtype),
            )
        return (
            rms_norm_f32(partial, q_ln_w, eps).to(out_dtype),
            rms_norm_f32(partial, k_ln_w, eps).to(out_dtype),
            rms_norm_f32(partial, v_ln_w, eps).to(out_dtype),
        )
    if _use_triton_op(partial, use_fast_kernels, nb, check_d=True):
        pc = partial.contiguous()
        qc = query_3.squeeze(1).contiguous()
        wc = torch.stack([q_ln_w, k_ln_w, v_ln_w], dim=0).contiguous()
        bl = [b.contiguous() for b in normed_blocks]
        N, D = pc.shape
        y = torch.empty((3, N, D), device=pc.device, dtype=out_dtype)
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 3)
        b_ptrs = _pad_block_ptrs(bl, pc)
        stride_bn = bl[0].stride(0) if nb > 0 else D
        _ar_nq_fwd_kernel[(triton.cdiv(N, rows), 3)](
            pc, qc, wc, *b_ptrs, y,
            pc.stride(0), stride_bn, y.stride(0), y.stride(1),
            N, D, D ** -0.5, float(eps),
            NB=nb, FUSE_LN=True, BLOCK_D=bd, ROWS_PER_CTA=rows, num_warps=_pick_warps(bd),
        )
        return y[0], y[1], y[2]
    qh, kh, vh = block_attn_res_ref(normed_blocks, partial, query_3, eps)
    return (
        rms_norm_f32(qh, q_ln_w, eps).to(out_dtype),
        rms_norm_f32(kh, k_ln_w, eps).to(out_dtype),
        rms_norm_f32(vh, v_ln_w, eps).to(out_dtype),
    )


def _far_fwd_torch(qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor, cu_f: torch.Tensor, win_left: int, q_chunk: int = 512):
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    scale = HD ** -0.5
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        if b <= a:
            continue
        doc_len = b - a
        for q0 in range(0, doc_len, q_chunk):
            q1 = min(doc_len, q0 + q_chunk)
            nq = q1 - q0
            k0 = max(0, q0 - win_left) if win_left >= 0 else 0
            k1 = q1
            lk = k1 - k0
            qs = qf[a + q0:a + q1].float().view(nq, KV, rep, HD)
            ks = kf[a + k0:a + k1].float()
            vs = vf[a + k0:a + k1].float()
            sc = torch.einsum("qkrd,lkd->qkrl", qs, ks).reshape(nq, H, lk) * scale
            lag = torch.arange(q0, q1, device=qf.device)[:, None] - torch.arange(k0, k1, device=qf.device)[None, :]
            bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
            sc = sc.masked_fill(bad[:, None, :], float("-inf"))
            lse[:, a + q0:a + q1] = torch.logsumexp(sc, dim=-1).transpose(0, 1)
            probs = torch.softmax(sc, dim=-1)
            out[a + q0:a + q1] = torch.einsum("qkrl,lkd->qkrd", probs.view(nq, KV, rep, lk), vs).reshape(nq, H, HD)
    return out.to(qf.dtype), lse


def inkling_attn_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    use_fast_kernels: bool = True,
) -> torch.Tensor:
    N, H, HD = q.shape
    if N == 0:
        return q.new_empty((0, H, HD))
    is_pow2 = (HD > 0 and (HD & (HD - 1)) == 0) and (rel_states.shape[-1] > 0 and (rel_states.shape[-1] & (rel_states.shape[-1] - 1)) == 0)
    if not (_use_triton_op(q, use_fast_kernels) and is_pow2):
        return inkling_attn_chunked_ref(q, k, v, rel_states, rel_proj_w, sinks, doc_start, is_sliding, window, rel_ext)

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    r = rel_states.to(qc.dtype).contiguous()
    P = rel_proj_w.float().contiguous()
    sinks_f = sinks.float().contiguous()
    use_far = (not is_sliding) or (window > rel_ext)
    b_sliding = True if use_far else is_sliding
    b_window = rel_ext if use_far else window

    BM, BN, NW, NST = _FWD_TILE
    nb_m = triton.cdiv(N, BM)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if b_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (b_window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()

    out = torch.empty_like(qc)
    lse = torch.empty((N, H), dtype=torch.float32, device=qc.device)
    _band_fwd_kernel[(nb_m, H)](
        qc, kc, vc, r, P, sinks_f, doc_start, kv_lo, out, lse,
        qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // kc.shape[1], HD=HD, DR=r.shape[-1], REL=rel_ext, WINDOW=b_window,
        IS_SLIDING=b_sliding, BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN),
        num_warps=NW, num_stages=NST,
    )
    if not use_far:
        return out

    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    cu_f = F.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32)
    tot = int(cu_f[-1].item())
    if tot == 0:
        return out
    mx = int(lens.max().item()) if lens.numel() else 0
    pos = torch.arange(tot, device=doc_start.device) - torch.repeat_interleave(cu_f[:-1].long(), lens, output_size=tot)
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    idx_q = idx_k + rel_ext
    win_left = -1 if not is_sliding else (window - rel_ext - 1)
    qf, kf, vf = qc[idx_q], kc[idx_k], vc[idx_k]
    fa = _far_backend(qf, use_fast_kernels)
    if fa is not None:
        o_f, lse_f = fa._flash_attn_forward(
            qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
            None, None, None, None, None, None, None, None, None, HD ** -0.5,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
    else:
        o_f, lse_f = _far_fwd_torch(qf, kf, vf, cu_f, win_left)
    lse_b = lse[idx_q]
    lse_t = torch.logaddexp(lse_b, lse_f.t())
    o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
    out[idx_q] = o_m.to(qc.dtype)
    return out


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 5)) % full_every
        self.is_sliding = (layer_idx % full_every) != full_offset
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"]) == 0
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = int(rel_ext)
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], meta, use_fast_kernels: bool = True):
        doc_start, doc_end, log_scale, same1, same2, same3 = meta
        dtype = hidden_states.dtype
        N = hidden_states.shape[0]
        block_residual = hidden_states

        if self.is_sliding:
            q_in = block_attn_res_rms_norm(
                normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype, use_fast_kernels
            )
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype)).view(N, self.H, self.hd)
            q = scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip)
            k_raw = F.linear(q_in, self.k_proj.weight.to(dtype))
            k_conv = static_sconv(k_raw, self.k_sconv, same1, same2, same3, use_fast_kernels).view(N, self.KV, self.hd)
            k = l2_clip(k_conv, self.qk_clip)
            v_raw = F.linear(q_in, self.v_proj.weight.to(dtype))
            v_conv = static_sconv(v_raw, self.v_sconv, same1, same2, same3, use_fast_kernels).view(N, self.KV, self.hd)
            v = unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)
            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip)
        else:
            q_in, k_in, v_in = block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, self.attn_res_query,
                self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype, use_fast_kernels,
            )
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype)).view(N, self.H, self.hd)
            q = (scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)
            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = dynamic_sconv(k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV).view(N, self.KV, self.hd)
            k = l2_clip(k_conv, self.qk_clip)
            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            v_conv = dynamic_sconv(v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV).view(N, self.KV, self.hd)
            v = unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)
            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = (scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)

        attn_out = inkling_attn_fast(
            q, k, v, rel_states, self.rel_proj.weight, sinks, doc_start, doc_end,
            self.is_sliding, self.window, self.rel_ext, use_fast_kernels,
        )
        gate = torch.sigmoid(F.linear(q_in, self.o_gate_proj.weight.to(dtype)).float())
        gated = (attn_out.reshape(N, -1).float() * gate).to(dtype)
        proj = F.linear(gated, self.o_proj.weight.to(dtype))
        a_f32 = static_sconv(proj, self.post_attn_sconv, same1, same2, same3, use_fast_kernels).float()
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()

        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_out(block_residual, self.eps, dtype, use_fast_kernels)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        act_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        m_h = block_attn_res_rms_norm(
            mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, act_dt, use_fast_kernels
        )
        g_mlp = F.linear(m_h, self.gate_proj.weight.to(act_dt)).float()
        u_mlp = F.linear(m_h, self.up_proj.weight.to(act_dt)).float()
        act = (softcap(g_mlp, self.gate_cap) * torch.sigmoid(g_mlp) * softcap(u_mlp, self.up_cap)).to(act_dt)
        m_out = F.linear(act, self.down_proj.weight.to(act_dt))
        m_f32 = static_sconv(m_out, self.post_mlp_sconv, same1, same2, same3, use_fast_kernels).float()
        if self.post_mlp_scale is not None:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        if int(self.c.get("loop_num_passes", 1)) != 1:
            raise ValueError(f"Inference-only ladder module expects loop_num_passes == 1, got {self.c.get('loop_num_passes')}")
        D = int(self.c["hidden"])
        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", False)):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(int(self.c["layers"]))])
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False)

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

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, use_fast_kernels: bool = True) -> torch.Tensor:
        eps = float(self.c["eps"])
        meta = build_doc_meta(cu_seqlens, ids.numel(), int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"]))
        same1 = meta[3]
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        hidden_states = rms_norm(self.embed(ids), self.embed_norm, eps).to(act_dt)
        if self.smear_proj is not None:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()
            )
            if hidden_states.shape[0] > 1:
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)

        normed_blocks: list[torch.Tensor] = []
        for blk in self.layers:
            hidden_states, nbr = blk(hidden_states, normed_blocks, meta, use_fast_kernels=use_fast_kernels)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
        return block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, act_dt, use_fast_kernels
        )


class _SwarmCache:
    """Per-sequence KV, 4-tap short-convolution, and SmearGate state."""

    def __init__(self, model: Inkling2Mini, cap: int, dtype: torch.dtype, device: torch.device):
        D = int(model.c["hidden"])
        self.cap = int(cap)
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        self.K = [z(self.cap, int(blk.KV), int(blk.hd)) for blk in model.layers]
        self.V = [z(self.cap, int(blk.KV), int(blk.hd)) for blk in model.layers]
        self.kraw = [z(self.cap, int(blk.KV) * int(blk.hd)) for blk in model.layers]
        self.vraw = [z(self.cap, int(blk.KV) * int(blk.hd)) for blk in model.layers]
        self.pa = [z(self.cap, D) for _ in model.layers]
        self.pm = [z(self.cap, D) for _ in model.layers]
        self.h0 = z(self.cap, D)
        self.ids: list[int] = []
        self.eos_pos: list[int] = []

    @property
    def T(self) -> int:
        return len(self.ids)

    def truncate(self, T: int):
        assert 0 <= T <= self.T
        del self.ids[T:]
        del self.eos_pos[bisect.bisect_left(self.eos_pos, T):]


class _SwarmIncrementalDecoder:
    """KV + 4-tap short-conv + SmearGate cached decoder matching whole-window forward logits."""

    def __init__(self, M: "_M", min_rows: int = 256, down_rows: int = 128):
        self.M = M
        self.model = M.model
        c = self.model.c
        self.dev = M.device
        self.cuda = self.dev.type == "cuda"
        self.fast = M.use_fast_kernels
        self.dt = torch.bfloat16 if self.cuda else torch.float32
        self.eos = int(M.eos_id)
        self.cap = int(M.context)
        self.down_rows = int(down_rows) if self.cuda else 0
        self.min_rows = max(1, int(min_rows)) if self.cuda else 1
        self.eps = float(c["eps"])

        self.kernels = False
        if self.cuda and self.fast and _HAS_TRITON:
            ok = True
            for blk in self.model.layers:
                hd_ok = blk.hd > 0 and (blk.hd & (blk.hd - 1)) == 0
                dr_ok = blk.d_rel > 0 and (blk.d_rel & (blk.d_rel - 1)) == 0
                if not (hd_ok and dr_ok):
                    ok = False
                    break
                if not blk.is_sliding or blk.window > blk.rel_ext:
                    probe = torch.zeros(1, blk.H, blk.hd, dtype=self.dt, device=self.dev)
                    if _far_backend(probe, True) is None:
                        ok = False
                        break
            self.kernels = ok

        dt = self.dt
        self.w = []
        self.P_ref = []
        with torch.no_grad():
            for blk in self.model.layers:
                cast = lambda lin: lin.weight.detach().to(dt)  # noqa: E731
                wb = dict(
                    q=cast(blk.q_proj), k=cast(blk.k_proj), v=cast(blk.v_proj),
                    sink=cast(blk.sink_proj), rel=cast(blk.rel_linear),
                    og=cast(blk.o_gate_proj), o=cast(blk.o_proj),
                    g=cast(blk.gate_proj), u=cast(blk.up_proj), d=cast(blk.down_proj),
                )
                if not blk.is_sliding:
                    wb["kp"] = cast(blk.k_sconv_proj)
                    wb["vp"] = cast(blk.v_sconv_proj)
                self.w.append(wb)
                self.P_ref.append(blk.rel_proj.weight.detach().to(dt).float())
            self.Pf = [blk.rel_proj.weight.detach().float().contiguous() for blk in self.model.layers]
            self.smear_w = None if self.model.smear_proj is None else self.model.smear_proj.detach().unsqueeze(0).to(dt)
            self.W_head = self.model.lm_head.weight.detach().to(dt).contiguous()
            self.lin_pad, self.dconv_pad, self.head_pad = self._calibrate_gemm_pads()
        self.headroom = max(32, self.min_rows)

    def _calibrate_gemm_pads(self):
        if not self.cuda:
            return {}, {}, 0
        lin_pad, dconv_pad = {}, {}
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
                n_16 = (BIG // m) if W.shape[0] < 64 else max(1, min(8, BIG // m))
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

        if self.down_rows > 0:
            seen_down = set()
            for wb in self.w:
                W = wb["d"]
                sh = (W.shape[1], W.shape[0])
                if sh not in seen_down:
                    seen_down.add(sh)
                    lin_pad[sh] = max(self.down_rows, min_exact_pad(W, max(self.down_rows, self.min_rows)))

        if self.min_rows <= 1:
            return lin_pad, dconv_pad, 0

        seen_lin = set(lin_pad)
        for wb in self.w:
            for k_nm in ("q", "k", "v", "sink", "rel", "og", "o", "g", "u"):
                W = wb[k_nm]
                sh = (W.shape[1], W.shape[0])
                if sh not in seen_lin:
                    seen_lin.add(sh)
                    m = min_exact_pad(W, self.min_rows)
                    if m > self.min_rows:
                        lin_pad[sh] = m
            if "kp" in wb:
                W = wb["kp"]
                sh = (W.shape[1], W.shape[0])
                if sh not in dconv_pad:
                    m0 = 3 + self.min_rows
                    m = min_exact_pad(W, m0)
                    if m > m0:
                        dconv_pad[sh] = m
        if self.smear_w is not None:
            W = self.smear_w
            sh = (W.shape[1], W.shape[0])
            if sh not in seen_lin:
                m = min_exact_pad(W, self.min_rows)
                if m > self.min_rows:
                    lin_pad[sh] = m

        x_h = get_x(self.W_head.shape[1])
        ref_h = F.linear(x_h[:4096], self.W_head)
        head_pad = 4096
        for m in [c for c in (self.min_rows, 256, 512, 1024, 2048, 4096) if c >= self.min_rows]:
            ok = all(
                torch.equal(F.linear(x_h[s * m:(s + 1) * m], self.W_head), ref_h[s * m:(s + 1) * m])
                for s in range(max(1, min(4, 4096 // m)))
            )
            if ok:
                xp = x_h.new_zeros((m, self.W_head.shape[1]))
                xp[:25] = x_h[:25]
                ok = torch.equal(F.linear(xp, self.W_head)[:25], ref_h[:25])
            if ok:
                head_pad = m
                break
        return lin_pad, dconv_pad, head_pad

    def new_cache(self) -> _SwarmCache:
        return _SwarmCache(self.model, self.cap + self.headroom, self.dt, self.dev)

    def _lin(self, x: torch.Tensor, W: torch.Tensor, is_step: bool, is_down: bool = False) -> torch.Tensor:
        n = x.shape[0]
        if not is_step:
            if is_down and n < self.down_rows:
                xp = x.new_zeros((self.down_rows, x.shape[1]))
                xp[:n] = x
                return F.linear(xp, W)[:n]
            return F.linear(x, W)
        m = self.lin_pad.get((W.shape[1], W.shape[0]), 0)
        if n < m:
            xp = x.new_zeros((m, x.shape[1]))
            xp[:n] = x
            return F.linear(xp, W)[:n]
        return F.linear(x, W)

    def head(self, h: torch.Tensor, pad_small: bool = True) -> torch.Tensor:
        W = self.W_head
        n = h.shape[0]
        if pad_small and 0 < n < self.head_pad:
            hp = h.new_zeros((self.head_pad, h.shape[1]))
            hp[:n] = h
            return F.linear(hp, W)[:n].float()
        out = torch.empty((n, W.shape[0]), dtype=torch.float32, device=h.device)
        for i in range(0, n, 4096):
            out[i:i + 4096] = F.linear(h[i:i + 4096], W).float()
        return out

    def _doc_starts(self, cache: _SwarmCache, chunk: list[int]) -> list[int]:
        T = cache.T
        ds = []
        e = cache.eos_pos[-1] if cache.eos_pos else -1
        prev = cache.ids[-1] if T else None
        for i, t in enumerate(chunk):
            if prev == self.eos:
                e = T + i - 1
            ds.append(e + 1)
            prev = t
        return ds

    def _attend_step_kernels(self, blk: Block, li: int, q, rel_states, sinks, Kc, Vc, pos, ds, ds_i32, T: int, ds0: int):
        REL, dt, n = blk.rel_ext, q.dtype, q.shape[0]
        win = blk.window
        use_far = (not blk.is_sliding) or (win > REL)
        b_win = REL if use_far else win
        qc = q.contiguous()
        rc = rel_states.to(dt).contiguous()
        sf = sinks.float().contiguous()
        BM, BN, NW, NST = _FWD_TILE
        out = torch.empty_like(qc)
        lse = torch.empty((n, blk.H), dtype=torch.float32, device=qc.device)
        _band_decode_kernel[(triton.cdiv(n, BM) + 1, blk.H)](
            qc, Kc, Vc, rc, self.Pf[li], sf, ds_i32, pos[:1], out, lse,
            qc.stride(0), qc.stride(1), Kc.stride(0), Kc.stride(1), rc.stride(0), rc.stride(1), sf.stride(0),
            n, blk.hd ** -0.5,
            GQA=blk.H // Kc.shape[1], HD=blk.hd, DR=rc.shape[-1], REL=REL, B_WIN=b_win,
            BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )
        if not use_far:
            return out
        Lk = T + n - REL - ds0
        if Lk <= 0:
            return out
        cu_k = torch.tensor([ds0, ds0 + Lk], dtype=torch.int32, device=qc.device)
        win_left = -1 if not blk.is_sliding else (win - REL - 1)
        qf = qc if n > 1 else torch.cat([qc, qc])
        nf = qf.shape[0]
        cu_q = torch.tensor([0, nf], dtype=torch.int32, device=qc.device)
        fa = _far_backend(qf, True)
        o_f, lse_f = fa._flash_attn_forward(
            qf, Kc, Vc, None, None, None, None, cu_q, cu_k, None, None, None, nf, Lk,
            None, None, None, None, None, None, None, None, None, blk.hd ** -0.5,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        if n == 1:
            o_f, lse_f = o_f[1:], lse_f[:, 1:]
        has = (pos - ds) >= REL
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse, lse_ft)
        o_m = out.float() * torch.exp(lse - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        return torch.where(has[:, None, None], o_m.to(dt), out)

    def _attend_step_torch(self, blk: Block, li: int, q, rel_states, sinks, Kc, Vc, pos, ds, T: int, n: int):
        H, KV, hd, REL = blk.H, blk.KV, blk.hd, blk.rel_ext
        use_far = (not blk.is_sliding) or (blk.window > REL)
        b_win = REL if use_far else blk.window
        rep = H // KV
        dt = q.dtype
        scale = hd ** -0.5
        qf = q.float().view(n, KV, rep, hd)
        lo, hi = max(0, T - (b_win - 1)), T + n
        Kb, Vb = Kc[lo:hi], Vc[lo:hi]
        j = torch.arange(lo, hi, device=q.device)
        Lb = j.shape[0]
        lag = pos[:, None] - j[None, :]
        ok = (lag >= 0) & (lag < b_win) & (j[None, :] >= ds[:, None])
        s = torch.einsum("nkrd,lkd->nkrl", qf, Kb.float()).reshape(n, H, Lb) * scale
        rl = F.linear(rel_states.float(), self.P_ref[li])
        bias = rl.gather(2, lag.clamp(0, REL - 1)[:, None, :].expand(n, H, Lb))
        if b_win > REL:
            bias = bias.masked_fill(lag[:, None, :] >= REL, 0.0)
        s = (s + bias).masked_fill(~ok[:, None, :], float("-inf"))
        m = torch.maximum(s.amax(-1), sinks)
        p = torch.exp(s - m[..., None])
        l = p.sum(-1) + torch.exp(sinks - m)
        o = torch.einsum("nkrl,lkd->nkrd", p.view(n, KV, rep, Lb), Vb.float()).reshape(n, H, hd)
        out = (o / l[..., None]).to(dt)
        fhi = hi - REL
        if not use_far or fhi <= 0:
            return out
        Kf, Vf = Kc[:fhi], Vc[:fhi]
        jf = torch.arange(fhi, device=q.device)
        Lf = jf.shape[0]
        flag = pos[:, None] - jf[None, :]
        okf = (flag >= REL) & (jf[None, :] >= ds[:, None])
        if blk.is_sliding:
            okf = okf & (flag < blk.window)
        sf = torch.einsum("nkrd,lkd->nkrl", qf, Kf.float()).reshape(n, H, Lf) * scale
        sf = sf.masked_fill(~okf[:, None, :], float("-inf"))
        mf = sf.amax(-1)
        has = okf.any(-1)
        mf = torch.where(has[:, None], mf, torch.zeros_like(mf))
        pf = torch.exp(sf - mf[..., None])
        lf = pf.sum(-1)
        lf_safe = torch.where(has[:, None], lf, torch.ones_like(lf))
        of = torch.einsum("nkrl,lkd->nkrd", pf.view(n, KV, rep, Lf), Vf.float()).reshape(n, H, hd)
        of = (of / lf_safe[..., None]).to(dt)
        lse_b = m + torch.log(l)
        lse_f = torch.where(has[:, None], mf + torch.log(lf_safe), torch.full_like(mf, float("-inf")))
        lse_t = torch.logaddexp(lse_b, lse_f)
        om = out.float() * torch.exp(lse_b - lse_t)[..., None] + of.float() * torch.exp(lse_f - lse_t)[..., None]
        return torch.where(has[:, None, None], om.to(dt), out)

    @torch.inference_mode()
    def prefill(self, cache: _SwarmCache, ids: list[int]):
        ids = [int(t) for t in ids]
        N = len(ids)
        assert 0 < N <= cache.cap
        cache.ids, cache.eos_pos = [], []
        if self.cuda and self.min_rows > 1 and N < self.min_rows:
            self.step(cache, ids, return_logits=False)
            return
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
        cu, _ = doc_boundaries(ids_t[None], eos_id=self.eos)
        c = self.model.c
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu, N, int(c["log_scaling_n_floor"]), float(c["log_scaling_alpha"])
        )
        hs = rms_norm(self.model.embed(ids_t), self.model.embed_norm, self.eps).to(self.dt)
        cache.h0[:N] = hs
        if self.model.smear_proj is not None:
            prev_h = F.pad(hs[:-1].float() * same1, (0, 0, 1, 0)) if N > 1 else torch.zeros_like(hs, dtype=torch.float32)
            g_sm = 0.20 * torch.sigmoid(self._lin(hs, self.smear_w, False).float() + self.model.smear_bias.float())
            hs = ((1.0 - g_sm) * hs.float() + g_sm * prev_h).to(self.dt)

        normed_blocks: list[torch.Tensor] = []
        for li, blk in enumerate(self.model.layers):
            w = self.w[li]
            block_residual = hs
            if blk.is_sliding:
                q_in = block_attn_res_rms_norm(normed_blocks, hs, blk.attn_res_query, blk.input_layernorm, blk.eps, self.dt, self.fast)
                q_raw = self._lin(q_in, w["q"], False).view(N, blk.H, blk.hd)
                q = scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
                k_raw = self._lin(q_in, w["k"], False)
                cache.kraw[li][:N] = k_raw
                k = l2_clip(static_sconv(k_raw, blk.k_sconv, same1, same2, same3, self.fast).view(N, blk.KV, blk.hd), blk.qk_clip)
                v_raw = self._lin(q_in, w["v"], False)
                cache.vraw[li][:N] = v_raw
                v = unweighted_rms_norm_f32(static_sconv(v_raw, blk.v_sconv, same1, same2, same3, self.fast).view(N, blk.KV, blk.hd), blk.eps).to(self.dt)
                sinks = self._lin(q_in, w["sink"], False).float()
                rel_states = scaled_l2_clip(self._lin(q_in, w["rel"], False).view(N, blk.H, blk.d_rel), blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
            else:
                q_in, k_in, v_in = block_attn_res_rms_norm_3way(
                    normed_blocks, hs, blk.attn_res_query,
                    blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, self.dt, self.fast,
                )
                ls = log_scale[:, None, None]
                q = (scaled_l2_clip(self._lin(q_in, w["q"], False).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls).to(self.dt)
                k_raw = self._lin(k_in, w["k"], False)
                cache.kraw[li][:N] = k_raw
                k = l2_clip(dynamic_sconv(k_raw, k_in, blk.k_sconv_static, w["kp"], same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd), blk.qk_clip)
                v_raw = self._lin(v_in, w["v"], False)
                cache.vraw[li][:N] = v_raw
                v = unweighted_rms_norm_f32(dynamic_sconv(v_raw, v_in, blk.v_sconv_static, w["vp"], same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd), blk.eps).to(self.dt)
                sinks = self._lin(q_in, w["sink"], False).float()
                rel_states = (scaled_l2_clip(self._lin(q_in, w["rel"], False).view(N, blk.H, blk.d_rel), blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(self.dt)
            cache.K[li][:N] = k
            cache.V[li][:N] = v
            attn_out = inkling_attn_fast(
                q, k, v, rel_states, blk.rel_proj.weight, sinks, doc_start, doc_end,
                blk.is_sliding, blk.window, blk.rel_ext, self.fast,
            )
            gate = torch.sigmoid(self._lin(q_in, w["og"], False).float())
            proj = self._lin((attn_out.reshape(N, -1).float() * gate).to(self.dt), w["o"], False)
            cache.pa[li][:N] = proj
            a_f32 = static_sconv(proj, blk.post_attn_sconv, same1, same2, same3, self.fast).float()
            if blk.post_attn_scale is not None:
                a_f32 = a_f32 * blk.post_attn_scale.float()
            if blk.is_block_boundary:
                nbr = unweighted_rms_norm_out(block_residual, blk.eps, self.dt, self.fast)
                mlp_blocks = [*normed_blocks, nbr]
                residual = a_f32
            else:
                nbr = None
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32
            m_h = block_attn_res_rms_norm(mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, self.dt, self.fast)
            g_mlp = self._lin(m_h, w["g"], False).float()
            u_mlp = self._lin(m_h, w["u"], False).float()
            act = (softcap(g_mlp, blk.gate_cap) * torch.sigmoid(g_mlp) * softcap(u_mlp, blk.up_cap)).to(self.dt)
            m_out = self._lin(act, w["d"], False, is_down=True)
            cache.pm[li][:N] = m_out
            m_f32 = static_sconv(m_out, blk.post_mlp_sconv, same1, same2, same3, self.fast).float()
            if blk.post_mlp_scale is not None:
                m_f32 = m_f32 * blk.post_mlp_scale.float()
            hs = (residual + m_f32).to(self.dt)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
        cache.ids = ids
        cache.eos_pos = [i for i, t in enumerate(ids) if t == self.eos]

    @torch.inference_mode()
    def step(self, cache: _SwarmCache, chunk: list[int], return_logits: bool = True) -> torch.Tensor | None:
        T, n = cache.T, len(chunk)
        nb = max(n, self.min_rows)
        assert T + nb <= cache.cap
        pos = torch.arange(T, T + nb, device=self.dev)
        ds_list = self._doc_starts(cache, chunk)
        ds = torch.tensor(ds_list + [ds_list[-1]] * (nb - n), dtype=torch.long, device=self.dev)
        ds_i32 = ds.to(torch.int32)
        ids_t = torch.tensor(chunk + [0] * (nb - n), dtype=torch.long, device=self.dev)
        c = self.model.c
        dpos = pos - ds
        log_scale = 1.0 + float(c["log_scaling_alpha"]) * torch.log(
            ((dpos.to(torch.int32) + 1).float() / float(c["log_scaling_n_floor"])).clamp(min=1.0)
        )
        same = [((pos - k) >= ds).float() for k in (1, 2, 3)]
        z = lambda k: torch.zeros(k, dtype=torch.float32, device=self.dev)  # noqa: E731
        sw = (
            torch.cat([z(2), same[0]]).unsqueeze(-1),
            torch.cat([z(1), same[1]]).unsqueeze(-1),
            same[2].unsqueeze(-1),
        )
        same1_step = same[0].unsqueeze(-1)

        def hist3(buf):
            return buf[T - 3:T] if T >= 3 else torch.cat([buf.new_zeros((3 - T, buf.shape[1])), buf[:T]])

        def conv_step(x, w3, buf):
            xw = torch.cat([hist3(buf), x])
            buf[T:T + nb] = x
            return static_sconv(xw, w3, *sw, self.fast)[3:]

        def dconv_step(x, dyn_in, st_w3, w_proj, kv, buf):
            xw = torch.cat([hist3(buf), x])
            dw = torch.cat([dyn_in.new_zeros((3, dyn_in.shape[1])), dyn_in])
            buf[T:T + nb] = x
            pad_m = self.dconv_pad.get((w_proj.shape[1], w_proj.shape[0]), 0)
            nw = xw.shape[0]
            if nw < pad_m:
                rem = pad_m - nw
                xw_p = torch.cat([xw, xw.new_zeros((rem, xw.shape[1]))])
                dw_p = torch.cat([dw, dw.new_zeros((rem, dw.shape[1]))])
                sw_p = tuple(torch.cat([s, s.new_zeros((rem, 1))]) for s in sw)
                return dynamic_sconv(xw_p, dw_p, st_w3, w_proj, *sw_p, kv)[3:nw]
            return dynamic_sconv(xw, dw, st_w3, w_proj, *sw, kv)[3:]

        hs = rms_norm(self.model.embed(ids_t), self.model.embed_norm, self.eps).to(self.dt)
        prev0 = cache.h0[T - 1:T] if T > 0 else cache.h0.new_zeros((1, cache.h0.shape[1]))
        prev = torch.cat([prev0, hs[:-1]])
        cache.h0[T:T + nb] = hs
        if self.model.smear_proj is not None:
            g_sm = 0.20 * torch.sigmoid(self._lin(hs, self.smear_w, True).float() + self.model.smear_bias.float())
            hs = ((1.0 - g_sm) * hs.float() + g_sm * (prev.float() * same1_step)).to(self.dt)

        normed_blocks: list[torch.Tensor] = []
        for li, blk in enumerate(self.model.layers):
            w = self.w[li]
            block_residual = hs
            if blk.is_sliding:
                q_in = block_attn_res_rms_norm(normed_blocks, hs, blk.attn_res_query, blk.input_layernorm, blk.eps, self.dt, self.fast)
                q = scaled_l2_clip(self._lin(q_in, w["q"], True).view(nb, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
                k = l2_clip(conv_step(self._lin(q_in, w["k"], True), blk.k_sconv, cache.kraw[li]).view(nb, blk.KV, blk.hd), blk.qk_clip)
                v = unweighted_rms_norm_f32(conv_step(self._lin(q_in, w["v"], True), blk.v_sconv, cache.vraw[li]).view(nb, blk.KV, blk.hd), blk.eps).to(self.dt)
                sinks = self._lin(q_in, w["sink"], True).float()
                rel_states = scaled_l2_clip(self._lin(q_in, w["rel"], True).view(nb, blk.H, blk.d_rel), blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
            else:
                q_in, k_in, v_in = block_attn_res_rms_norm_3way(
                    normed_blocks, hs, blk.attn_res_query,
                    blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, self.dt, self.fast,
                )
                ls = log_scale[:, None, None]
                q = (scaled_l2_clip(self._lin(q_in, w["q"], True).view(nb, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls).to(self.dt)
                k = l2_clip(dconv_step(self._lin(k_in, w["k"], True), k_in, blk.k_sconv_static, w["kp"], blk.KV, cache.kraw[li]).view(nb, blk.KV, blk.hd), blk.qk_clip)
                v = unweighted_rms_norm_f32(dconv_step(self._lin(v_in, w["v"], True), v_in, blk.v_sconv_static, w["vp"], blk.KV, cache.vraw[li]).view(nb, blk.KV, blk.hd), blk.eps).to(self.dt)
                sinks = self._lin(q_in, w["sink"], True).float()
                rel_states = (scaled_l2_clip(self._lin(q_in, w["rel"], True).view(nb, blk.H, blk.d_rel), blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(self.dt)

            Kc, Vc = cache.K[li], cache.V[li]
            Kc[T:T + nb] = k
            Vc[T:T + nb] = v
            if self.kernels:
                attn_out = self._attend_step_kernels(blk, li, q, rel_states, sinks, Kc, Vc, pos, ds, ds_i32, T, ds_list[0])
            else:
                attn_out = self._attend_step_torch(blk, li, q, rel_states, sinks, Kc, Vc, pos, ds, T, nb)

            gate = torch.sigmoid(self._lin(q_in, w["og"], True).float())
            proj = self._lin((attn_out.reshape(nb, -1).float() * gate).to(self.dt), w["o"], True)
            a_f32 = conv_step(proj, blk.post_attn_sconv, cache.pa[li]).float()
            if blk.post_attn_scale is not None:
                a_f32 = a_f32 * blk.post_attn_scale.float()
            if blk.is_block_boundary:
                nbr = unweighted_rms_norm_out(block_residual, blk.eps, self.dt, self.fast)
                mlp_blocks = [*normed_blocks, nbr]
                residual = a_f32
            else:
                nbr = None
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32
            m_h = block_attn_res_rms_norm(mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, self.dt, self.fast)
            g_mlp = self._lin(m_h, w["g"], True).float()
            u_mlp = self._lin(m_h, w["u"], True).float()
            act = (softcap(g_mlp, blk.gate_cap) * torch.sigmoid(g_mlp) * softcap(u_mlp, blk.up_cap)).to(self.dt)
            m_out = self._lin(act, w["d"], True, is_down=True)
            m_f32 = conv_step(m_out, blk.post_mlp_sconv, cache.pm[li]).float()
            if blk.post_mlp_scale is not None:
                m_f32 = m_f32 * blk.post_mlp_scale.float()
            hs = (residual + m_f32).to(self.dt)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]

        h_final = block_attn_res_rms_norm(
            normed_blocks, hs, self.model.final_input_query, self.model.norm, self.eps, self.dt, self.fast
        )
        cache.ids.extend(chunk)
        cache.eos_pos.extend(T + i for i, t in enumerate(chunk) if t == self.eos)
        if not return_logits:
            return None
        return self.head(h_final[:n], pad_small=True)


class _M:
    """SWE-PreTrain scoring and inference model wrapper for the swarm-recipe ladder."""

    def __init__(self, model: Inkling2Mini, tok: CopyTikTok, device: torch.device, context: int, use_fast_kernels: bool = True):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        st = getattr(tok, "special_tokens", {}) or {}
        self.eot_id = int(st.get("<|eot_id|>", model.c.get("eot_id", EOT_ID)))
        self.endcall_id = int(st["</tool_call>"]) if "</tool_call>" in st else None
        self.context = int(context)
        self.use_fast_kernels = bool(use_fast_kernels)
        self._head_cast = None
        self._decoder: _SwarmIncrementalDecoder | None = None

    def _get_head_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.model.lm_head.weight
        key = (int(w.data_ptr()), dtype, w.device)
        if self._head_cast is not None and self._head_cast[0] == key:
            return self._head_cast[1]
        wc = w.to(dtype).contiguous()
        self._head_cast = (key, wc)
        return wc

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, ids) -> str:
        return self.tok.decode(ids)

    def token_offsets(self, text: str):
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, _ = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, use_fast_kernels=self.use_fast_kernels)
        W = self._get_head_weight(h.dtype)
        V = int(W.shape[0])
        out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = F.linear(h[i:i + 4096], W).float()
        return out.view(B, T, V)

    @staticmethod
    def _draft(arr: np.ndarray, kmax: int = 24, nmax: int = 4) -> list[int]:
        T = len(arr)
        for n in range(min(nmax, T - 1), 0, -1):
            pat = arr[T - n:]
            cand = np.nonzero(arr[:T - n] == pat[0])[0]
            cand = cand[cand + n < T]
            for k in range(1, n):
                cand = cand[arr[cand + k] == pat[k]]
            if len(cand):
                p = int(cand[-1]) + n
                return arr[p:p + kmax].tolist()
        return []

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
            self._decoder = _SwarmIncrementalDecoder(self)
        if stop_tokens is None:
            stop_set = {self.eot_id, self.eos_id}
            if stop_on_tool_call and self.endcall_id is not None:
                stop_set.add(self.endcall_id)
        else:
            stop_set = {int(t) for t in stop_tokens}

        gen = rng or torch.Generator(device="cpu").manual_seed(0)
        cache = self._decoder.new_cache()
        if len(ids) > 1:
            self._decoder.prefill(cache, ids[:-1])

        arr = np.empty(max(len(ids), self.context) + 64, dtype=np.int64)
        arr[:len(ids)] = ids
        out: list[int] = []
        while len(out) < max_new_tokens and len(ids) < self.context:
            d = self._draft(arr[:len(ids)])
            d = d[:max(0, min(len(d), self.context - len(ids) - 1, max_new_tokens - len(out) - 1))]
            for j, t in enumerate(d):
                if t in stop_set:
                    d = d[:j]
                    break
            T0 = cache.T
            rows = self._decoder.step(cache, [ids[-1]] + d, return_logits=True)
            assert rows is not None
            acc = []
            for j in range(len(d) + 1):
                lg = rows[j]
                if temperature <= 0.0:
                    t = int(lg.argmax())
                    acc.append(t)
                    if j < len(d) and t == d[j]:
                        continue
                    break
                p = torch.softmax(lg / float(temperature), dim=-1).cpu()
                if j < len(d):
                    if torch.rand(1, generator=gen).item() < float(p[d[j]]):
                        acc.append(d[j])
                        continue
                    p[d[j]] = 0.0
                    p = p / p.sum()
                acc.append(int(torch.multinomial(p, 1, generator=gen)))
                break
            n_used = 0
            stop_hit = False
            for t in acc:
                n_used += 1
                arr[len(ids)] = t
                ids.append(t)
                out.append(t)
                str_endcall = stop_on_tool_call and self.endcall_id is None and "</tool_call>" in self.detokenize(out[-8:])
                if t in stop_set or str_endcall or len(out) >= max_new_tokens or len(ids) >= self.context:
                    stop_hit = (t in stop_set) or str_endcall
                    break
            cache.truncate(T0 + n_used)
            if stop_hit:
                break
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
        return self.detokenize(out_ids)


def load(out_dir: str, device="cuda", use_fast_kernels: bool | None = None) -> _M:
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tok = CopyTikTok.load(os.path.join(out_dir, "custom_tok.json"))
    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    for p in model.parameters():
        p.requires_grad_(False)
        if not bool(torch.isfinite(p).all()):
            raise ValueError(f"Non-finite parameter tensor detected when loading {out_dir}")
    model.eval()
    fast = _fast_kernels_enabled(use_fast_kernels)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), use_fast_kernels=fast)


