"""Selective activation checkpointing mode "sac_full" for Inkling 2 Mini blocks (A10, sr-42 / sr-43).

Ported from sr-42/kernel-a10-selective-ckpt (`a10_wave3_prod/sr43_sac_ckpt.py` `sac_full_block` and the
functions it calls, plus the fused `_pre` of `a10_wave3_prod/inkling_ckpt.py`). Only the one fixed mode is ported:
no memory probe or VRAM cap, no plan/auto selection, no A4/A6/A9/A11 hooks, no CUDA-graph detection, no plug-in
registry, no environment reads or writes, no dynamo config changes.

A "sac_full" block visit checkpoints nothing and replays nothing in backward. It runs the same ops as
`model.Block.forward`, but the attention output gate + o_proj, the SwiGLU MLP and the three short-conv epilogues run as
custom autograd functions that save only bf16 GEMM inputs/outputs and the short-conv outputs, instead of the fp32
intermediates Inductor's partitioner would save for an uncheckpointed `Block.forward` (about +2 GiB per 1.2B layer at
N = 32,768 against the "split" mode, which replays pre-attention and post-attention in backward).

    import inkling_ckpt; inkling_ckpt.set_mode("sac_full")   # inkling_ckpt.patch(M) routes Block visits here

A4 (kernel_a4, opt-in, default off): `set_a4(True)` routes the three short-conv epilogues to `a4_sconv`'s fused
short conv + scale (+ residual) ops, which save the short-conv input instead of its output (Part A), and the
pre-attention to `a4_sconv.SLIDE_PRE` / `FULL_PRE` (paired K/V short-conv kernels, Parts C and B).

"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import inkling_static_sconv as _ISC
except ImportError:
    _ISC = None

STATS = {"sac_full_visits": 0}
A4 = False


def set_a4(enabled: bool) -> bool:
    """Turn the A4 short-conv kernels on or off inside sac_full (a4_sconv.setup(M, ...) must run first when on)."""
    global A4
    if enabled:
        import a4_sconv
        if a4_sconv.SLIDE_PRE is None or a4_sconv.FULL_PRE is None:
            raise RuntimeError("set_a4(True) before a4_sconv.setup(M, ...)")
    A4 = bool(enabled)
    return A4


def _a4(part: str):
    """The a4_sconv module when A4 is on and `part` is enabled, else None."""
    if not A4:
        return None
    import a4_sconv
    return a4_sconv if a4_sconv.PARTS.get(part, False) else None


# ------------------------------------------------------------------------------------------------ elementwise helpers
def _attn_gate_fwd(attn_out_2d, gate_raw_dt):
    dt = gate_raw_dt.dtype
    gate = torch.sigmoid(gate_raw_dt.float())
    return (attn_out_2d.float() * gate).to(dt)


def _attn_gate_bwd(attn_out_2d, gate_raw_dt, d_gated_dt):
    dt = gate_raw_dt.dtype
    a_f = attn_out_2d.float()
    sig = torch.sigmoid(gate_raw_dt.float())
    gated = (a_f * sig).to(dt)
    dg_f = d_gated_dt.float()
    d_attn_2d = (dg_f * sig).to(attn_out_2d.dtype)
    d_gate_raw = torch.ops.aten.sigmoid_backward(dg_f * a_f, sig).to(dt)
    return gated, d_attn_2d, d_gate_raw


def _swiglu_fwd(gate_dt, up_dt, gate_cap: float, up_cap: float):
    gate = gate_dt.float()
    up = up_dt.float()
    return (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(
        gate_dt.dtype
    )


def _swiglu_bwd_and_act(gate_dt, up_dt, d_act_dt, gate_cap: float, up_cap: float):
    dt = gate_dt.dtype
    gate = gate_dt.float()
    up = up_dt.float()
    d_act = d_act_dt.float()
    th_g = torch.tanh(gate / gate_cap)
    sc_g = th_g * gate_cap
    sig_g = torch.sigmoid(gate)
    gs = sc_g * sig_g
    th_u = torch.tanh(up / up_cap)
    sc_u = th_u * up_cap
    act = (gs * sc_u).to(dt)
    d_gs = d_act * sc_u
    d_sc_u = d_act * gs
    d_up = torch.ops.aten.tanh_backward(d_sc_u * up_cap, th_u) / up_cap
    d_sc_g = d_gs * sig_g
    d_sig_g = d_gs * sc_g
    d_gate = torch.ops.aten.sigmoid_backward(d_sig_g, sig_g) + (
        torch.ops.aten.tanh_backward(d_sc_g * gate_cap, th_g) / gate_cap
    )
    return act, d_gate.to(dt), d_up.to(dt)


def _scale(sc_out, scale):
    out_f32 = sc_out.float()
    return out_f32 * scale.float() if scale is not None else out_f32


def _scale_add(sc_out, scale, block_residual):
    out_f32 = sc_out.float()
    if scale is not None:
        out_f32 = out_f32 * scale.float()
    return block_residual.float() + out_f32


def _mlp_tail(sc_out, scale, residual, out_dtype: torch.dtype):
    res = sc_out.float()
    if scale is not None:
        res = res * scale.float()
    return (residual + res).to(out_dtype)


def _scale_bwd(d_out, sc_out, scale):
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale


def _scale_pass_bwd(d_out, sc_out, scale, pass_dtype: torch.dtype):
    """Backward of `_scale_add` / `_mlp_tail`: grads of sc_out and scale, and the pass-through grad of the residual."""
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale, g_f.to(pass_dtype)


_EAGER = {
    "attn_gate_fwd": _attn_gate_fwd, "attn_gate_bwd": _attn_gate_bwd,
    "swiglu_fwd": _swiglu_fwd, "swiglu_bwd": _swiglu_bwd_and_act,
    "scale": _scale, "scale_add": _scale_add, "mlp_tail": _mlp_tail,
    "scale_bwd": _scale_bwd, "scale_pass_bwd": _scale_pass_bwd,
}
_FN = dict(_EAGER)
_COMPILED = False


def compile_helpers(**kw) -> None:
    """torch.compile the elementwise helpers (same call as model.compile_blocks); used on bf16 CUDA tensors, N >= 2048."""
    global _COMPILED
    if _COMPILED or not torch.cuda.is_available():
        return
    for k, fn in _EAGER.items():
        _FN[k] = torch.compile(fn, **kw)
    _COMPILED = True


def _h(name: str, t: torch.Tensor):
    if _COMPILED and t.is_cuda and t.dtype == torch.bfloat16 and int(t.shape[0]) >= 2048:
        return _FN[name]
    return _EAGER[name]


# ------------------------------------------------------------------------------------------------ autograd functions
class _AttnPostFn(torch.autograd.Function):
    """proj = o_proj((attn_out * sigmoid(o_gate_proj(q_in))).bf16); saves attn_out, q_in, gate_raw (bf16)."""

    @staticmethod
    def forward(ctx, attn_out, q_in, wo_gate, wo):
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        gate_raw_dt = F.linear(q_c, wo_gate.to(dt))
        gated = _h("attn_gate_fwd", gate_raw_dt)(attn_2d, gate_raw_dt)
        proj = F.linear(gated, wo.to(dt))
        ctx.orig_attn_shape = attn_out.shape
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wo_gate, wo)
        return proj

    @staticmethod
    def backward(ctx, d_proj):
        attn_2d, q_c, gate_raw_dt, wo_gate, wo = ctx.saved_tensors
        dt = q_c.dtype
        d_proj_c = d_proj.contiguous()
        d_gated_dt = torch.mm(d_proj_c, wo.to(dt))
        gated, d_attn_2d, d_gate_raw = _h("attn_gate_bwd", gate_raw_dt)(attn_2d, gate_raw_dt, d_gated_dt)
        d_wo = torch.mm(d_proj_c.t(), gated).to(wo.dtype) if ctx.needs_input_grad[3] else None
        d_wo_gate = torch.mm(d_gate_raw.t(), q_c).to(wo_gate.dtype) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, wo_gate.to(dt)) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo


class _SwigluFn(torch.autograd.Function):
    """out = down(softcap(gate) * sigmoid(gate) * softcap(up)); saves h, gate, up (bf16)."""

    @staticmethod
    def forward(ctx, h, wg, wu, wd, gate_cap: float, up_cap: float):
        dt = h.dtype
        h_c = h.contiguous()
        gate_dt = F.linear(h_c, wg.to(dt))
        up_dt = F.linear(h_c, wu.to(dt))
        act = _h("swiglu_fwd", gate_dt)(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, wd.to(dt))
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg, wu, wd)
        return out

    @staticmethod
    def backward(ctx, d_out):
        h_c, gate_dt, up_dt, wg, wu, wd = ctx.saved_tensors
        dt = h_c.dtype
        d_out_c = d_out.contiguous()
        d_act_dt = torch.mm(d_out_c, wd.to(dt))
        act, d_gate, d_up = _h("swiglu_bwd", gate_dt)(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)
        d_wd = torch.mm(d_out_c.t(), act).to(wd.dtype) if ctx.needs_input_grad[3] else None
        d_wu = torch.mm(d_up.t(), h_c).to(wu.dtype) if ctx.needs_input_grad[2] else None
        d_wg = torch.mm(d_gate.t(), h_c).to(wg.dtype) if ctx.needs_input_grad[1] else None
        d_h = (torch.mm(d_up, wu.to(dt)) + torch.mm(d_gate, wg.to(dt))) if ctx.needs_input_grad[0] else None
        return d_h, d_wg, d_wu, d_wd, None, None


def _sconv_bwd(M, gy, x, w3, same1, same2, same3, need_dx: bool, need_dw: bool):
    if not need_dx and not need_dw:
        return None, None
    if _ISC is not None and getattr(M, "static_sconv", None) is _ISC.static_sconv:
        dx, dw = _ISC.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)   # the op static_sconv's own backward runs
        return (dx if need_dx else None), (dw if need_dw else None)
    with torch.enable_grad():
        x_d = x.detach().requires_grad_(need_dx)
        w_d = w3.detach().requires_grad_(need_dw)
        sc = M.static_sconv(x_d, w_d, same1, same2, same3)
        inputs = [t for t, need in ((x_d, need_dx), (w_d, need_dw)) if need]
        grads = list(torch.autograd.grad(sc, inputs, gy))
    dx = grads.pop(0) if need_dx else None
    dw = grads.pop(0) if need_dw else None
    return dx, dw


class _SconvTailFn(torch.autograd.Function):
    """static_sconv(x) followed by one of three epilogues; saves x and the short-conv output (no replay in backward).

    kind "scale":     sc.float() * scale                          (block-boundary attention residual)
    kind "scale_add": block_residual.float() + sc.float() * scale  (non-boundary attention residual)
    kind "mlp_tail":  (residual + sc.float() * scale).to(dtype)    (block output)
    """

    @staticmethod
    def forward(ctx, M, kind: str, x, w, same1, same2, same3, scale, other, out_dtype):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        if kind == "scale":
            out = _h("scale", sc_out)(sc_out, scale)
        elif kind == "scale_add":
            out = _h("scale_add", sc_out)(sc_out, scale, other)
        else:
            out = _h("mlp_tail", sc_out)(sc_out, scale, other, out_dtype)
        ctx.M = M
        ctx.kind = kind
        ctx.has_scale = scale is not None
        ctx.x_dtype = x.dtype
        ctx.other_dtype = other.dtype if other is not None else None
        tensors = [x, w, same1, same2, same3, sc_out]
        if scale is not None:
            tensors.append(scale)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3, sc_out = saved[:6]
        scale = saved[6] if ctx.has_scale else None
        need_dx, need_dw = bool(ctx.needs_input_grad[2]), bool(ctx.needs_input_grad[3])
        need_dother = ctx.kind != "scale" and bool(ctx.needs_input_grad[8])
        d_scale = d_other = None
        if scale is not None and ctx.needs_input_grad[7]:
            if ctx.kind == "scale":
                d_sc, d_scale = _h("scale_bwd", sc_out)(d_out, sc_out, scale)
            else:
                d_sc, d_scale, d_pass = _h("scale_pass_bwd", sc_out)(d_out, sc_out, scale, ctx.other_dtype)
                d_other = d_pass if need_dother else None
        else:
            g_f = d_out.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            if need_dother:
                d_other = g_f.to(ctx.other_dtype)
        dx, dw = _sconv_bwd(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, None, dx, dw, None, None, None, d_scale, d_other, None


# ------------------------------------------------------------------------------------------------ block
def _pre_fused(M, blk, hidden_states, normed_blocks, messages, meta):
    """model.Block.forward up to the attention inputs (same branches, including the fused BlockAttnRes + RMSNorm)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
    if blk.is_sliding:
        if messages is None and fused:
            q_in = k_in = v_in = M._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        elif messages is None:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        a4 = _a4("C")
        q, k, v, rel_states, sinks = (a4.SLIDE_PRE if a4 is not None else M._SLIDE_PRE)(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if messages is None and fused:
            q_in, k_in, v_in = M._IAR2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        a4 = _a4("B")
        q, k, v, rel_states, sinks = (a4.FULL_PRE if a4 is not None else M._FULL_PRE)(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def sac_full_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Same outputs as blk(hidden_states, normed_blocks, messages, meta); nothing is replayed in backward."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    STATS["sac_full_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
    block_residual = hidden_states

    q, k, v, rel_states, sinks, q_in = _pre_fused(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = M._attn_call(blk, q, k, v, rel_states, sinks, meta)
    proj = _AttnPostFn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
    a4 = _a4("A") if (blk.post_attn_scale is not None and blk.post_mlp_scale is not None) else None
    if blk.is_block_boundary:
        if a4 is not None:
            residual = a4.static_sconv_scale(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        else:
            residual = _SconvTailFn.apply(M, "scale", proj, blk.post_attn_sconv, same1, same2, same3,
                                          blk.post_attn_scale, None, None)
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
    else:
        if a4 is not None:
            residual = a4.static_sconv_res(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                                           block_residual, False)
        else:
            residual = _SconvTailFn.apply(M, "scale_add", proj, blk.post_attn_sconv, same1, same2, same3,
                                          blk.post_attn_scale, block_residual, None)
        normed_br = None
        mlp_blocks = normed_blocks

    if messages is None and fused:
        m_h = M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
        )
    else:
        m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if messages is not None:
            m_in = blk.mlp_msg_gate(m_in, messages[3])
        mlp_dt = torch.bfloat16 if m_in.is_cuda else torch.float32   # as model._mlp_and_sconv
        m_h = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(mlp_dt)
    mlp_out = _SwigluFn.apply(m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                              float(blk.gate_cap), float(blk.up_cap))
    if a4 is not None:
        out = a4.static_sconv_res(mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual,
                                  dtype == torch.bfloat16)
        return (out if out.dtype == dtype else out.to(dtype)), normed_br
    out = _SconvTailFn.apply(M, "mlp_tail", mlp_out, blk.post_mlp_sconv, same1, same2, same3,
                             blk.post_mlp_scale, residual, dtype)
    return out, normed_br
