"""A4 short-convolution kernels for the host's "sac_full" mode (kernel_a4, sr-24).

Ported from sr-24/a4-joint-v2 (`sr-24/a4-joint-v2-merge/`): only the kernels one fixed configuration needs,
with fixed launch configs (no timing pickers, no selectors, no MODE/packed switches, no environment reads). The Triton
kernel bodies are verbatim; the host code is rewritten. Custom ops live in the `ka4::` namespace, so this module can be
imported beside the live `inkling_sconv` / `inkling_static_sconv` (the agent files re-register `sr71::dyn_sconv`).

Used only inside `sac_ckpt.sac_full_block` (grad enabled, act_ckpt on) when `sac_ckpt.set_a4(True)`; the eval and
scoring forward (`model.Block.forward`) never calls it.

Part A  `static_sconv_scale`, `static_sconv_res`: short conv + SublayerScale (+ residual add, + cast) in one pass,
        the short-conv output y is not saved; the backward recomputes it inside its scan (sr-71 "phase 4/5").
Part B  `dynamic_sconv_kv_proj`: full-attention layers; one GEMM per K and V for [w; w_proj], then one kernel for the
        K and V dynamic short convs (sr-24 "packed"); deterministic backward (no atomics).
Part C  `static_sconv_kv`: sliding layers; the K and V static short convs in one kernel (sr-35).

Off CUDA every op runs the live ops (`inkling_static_sconv.static_sconv_{fwd,bwd}_op`, `inkling_sconv.dyn_sconv_*`),
so the CPU math equals the live path.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import inkling_sconv as _LIVE_DYN
import inkling_static_sconv as _ISC

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_INV_SQRT9 = 1.0 / 3.0

# Fixed launch configs (sr-24 picks at the 1.2B shapes, N = 32,768; deterministic variants only).
RES_FWD_CFG = (16, 64, 4, 2)                 # (BLOCK_N, BLOCK_C, num_warps, num_stages): A4 FWD_CFG
RES3_BWD_CFG = {2048: (128, 128, 1, 3)}      # C -> (ROWS, BLOCK_C, num_warps, num_stages): "r128_c128w1"
RES3_BWD_DEFAULT = (64, 256, 2, 3)           # "r64_c256w2"
KV_FWD_CFG = (128, 128, 4)                   # dual_u4 (ROWS, BLOCK_C, num_warps): "dual_u4_r128_bc128_w4"
KV_BWD_CFG = (256, 128, 4)                   # split_u4: "split_u4_r256_bc128_w4"
DYN_FWD_CFG = (16, 4, 1, 2)                  # (ROWS, TILE_N, num_warps, num_stages): "scan_r16_u4_w1"
DYN_BWD_CFG = (32, 1, 1, 2)                  # scan, no atomics: "scan_r32_u1_w1"
_DYN_HDS = (16, 32, 64, 128, 256)

# Test hook for the Triton CPU interpreter (tests/test_a4_interp.py sets it; never set in training): CPU tensors take
# the kernel path, the inline-PTX exact-rounding helper and enable_fp_fusion are left out.
_INTERPRET = False

# Which parts sac_ckpt routes to this module (leg [0] switches them one at a time).
PARTS = {"A": True, "B": True, "C": True}

if _HAS_TRITON:
    # ---- Part A (sr-71 / sr-24, inkling_static_sconv.py lines 129-217): fused short conv + scale (+ residual) forward
    @triton.jit
    def _mul_add_rn(a, b, c):
        """fp32 `c + a * b` as two separately rounded ops (explicit `.rn`, never contracted into an FMA)."""
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t; mul.rn.f32 t, $1, $2; add.rn.f32 $0, $3, t; }",
            "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _sconv_res_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, SC_ptr, R_ptr, Y_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_rn, stride_yn, stride_on,
        N, C, inv_sqrt5,
        EXACT_RN: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STORE_Y: tl.constexpr = True,
        HAS_RES: tl.constexpr = True,
    ):
        """sr-71 G2 phase 1: `_static_sconv_fwd_kernel` (same-mask path, same op order) + epilogue
        `y = sconv(x).to(bf16)`; `out = (residual.float() + y.float() * scale).to(OUT dtype)`. Stores both y and out
        (phase 3, STORE_Y=False: out only; the backward recomputes y). HAS_RES=False (phase 5, block-boundary
        attention): `out = y.float() * scale`, no residual read."""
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

        xf0 = tl.load(
            X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)
        y = xf0 * w0[None, :]

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        x1 = tl.load(
            X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        x2 = tl.load(
            X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        x3 = tl.load(
            X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        yb = ((y + xf0) * inv_sqrt5).to(Y_ptr.dtype.element_ty)
        if STORE_Y:
            tl.store(Y_ptr + rows[:, None].to(tl.int64) * stride_yn + cols[None, :], yb, mask=mc2)

        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_RES:
            r = tl.load(
                R_ptr + rows[:, None].to(tl.int64) * stride_rn + cols[None, :], mask=mc2, other=0.0,
            ).to(tl.float32)
            if EXACT_RN:
                o = _mul_add_rn(yb.to(tl.float32), tl.broadcast_to(sc[None, :], (BLOCK_N, BLOCK_C)), r)
            else:
                o = r + yb.to(tl.float32) * sc[None, :]
        else:
            o = yb.to(tl.float32) * sc[None, :]
        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            o.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    # ---- Part A (lines 398-411): reverse-scan row/mask loaders
    @triton.jit
    def _scan_row(P, m, stride, cols, mask_c, N):
        v = (m >= 0) & (m < N)
        return tl.load(P + m.to(tl.int64) * stride + cols, mask=mask_c & v, other=0.0).to(tl.float32)

    @triton.jit
    def _scan_same(S_ptr, DS_ptr, m, stride_s, k: tl.constexpr, N, USE_DOC_START: tl.constexpr):
        # same_k[m]: rows m and m + k in one document (0 if m + k >= N)
        v = (m >= 0) & (m + k < N)
        if USE_DOC_START:
            ds = tl.load(DS_ptr + tl.minimum(m + k, N - 1), mask=v, other=N)
            return tl.where(v & (m >= ds), 1.0, 0.0)
        else:
            return tl.load(S_ptr + tl.maximum(m, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    # ---- Part A (lines 466-471): backward prologue gy = (g_out * scale).bf16 / sqrt(5)
    @triton.jit
    def _res_gy(GO_ptr, Y_ptr, m, stride_gn, cols, mask_c, N, sc, scale):
        # phase-1 prologue for one row: gy = (g_out.float() * sc).to(y.dtype), then the scan kernel's `* scale`
        go = _scan_row(GO_ptr, m, stride_gn, cols, mask_c, N)
        return (go * sc).to(Y_ptr.dtype.element_ty).to(tl.float32) * scale, go

    # ---- Part A (lines 531-611): phase-3/4 backward scan (y recomputed from x; optional d_residual store)
    @triton.jit
    def _halo_same(S_ptr, m, k: tl.constexpr, stride_s, N):
        # the forward kernel's same_k load for output row m: same_k[m - k], 0 if m < k
        v = (m >= k) & (m < N)
        return tl.load(S_ptr + tl.maximum(m - k, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _sconv_res3_bwd_scan_kernel(
        GO_ptr, X_ptr, W_ptr, SC_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr, DSC_PART_ptr, DRES_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn, stride_dres,
        N, C, scale,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        WRITE_DRES: tl.constexpr = False,
    ):
        """sr-71 G2 phase 3: `_sconv_res_bwd_scan_kernel` without the saved y. Each y row is recomputed from x rows
        m..m-3 (carried down the reverse scan) with the forward kernel's expression and op order, then rounded to
        x's dtype like the stored y was. Phase 4 (WRITE_DRES): also stores d_residual = g_out cast to the residual dtype
        (what the autograd graph otherwise does in a separate pass over g_out)."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        g1, _u1 = _res_gy(GO_ptr, X_ptr, m_end, stride_gn, cols, mask_c, N, sc, scale)
        g2, _u2 = _res_gy(GO_ptr, X_ptr, m_end + 1, stride_gn, cols, mask_c, N, sc, scale)
        g3, _u3 = _res_gy(GO_ptr, X_ptr, m_end + 2, stride_gn, cols, mask_c, N, sc, scale)
        xa = _scan_row(X_ptr, m_end - 1, stride_xn, cols, mask_c, N)
        xb = _scan_row(X_ptr, m_end - 2, stride_xn, cols, mask_c, N)
        xc = _scan_row(X_ptr, m_end - 3, stride_xn, cols, mask_c, N)
        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dsc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS):
            m = m_end - 1 - it
            g0, go = _res_gy(GO_ptr, X_ptr, m, stride_gn, cols, mask_c, N, sc, scale)
            xd = _scan_row(X_ptr, m - 3, stride_xn, cols, mask_c, N)
            if WRITE_DRES:
                tl.store(DRES_ptr + m.to(tl.int64) * stride_dres + cols, go.to(DRES_ptr.dtype.element_ty),
                         mask=mask_c & (m < N))
            # forward: y = x0*w0 + (x1*s1)*w1 + (x2*s2)*w2 + (x3*s3)*w3; yb = ((y + x0) * inv_sqrt5).to(x dtype)
            y = xa * w0
            y = y + (xb * _halo_same(S1_ptr, m, 1, stride_s1, N)) * w1
            y = y + (xc * _halo_same(S2_ptr, m, 2, stride_s2, N)) * w2
            y = y + (xd * _halo_same(S3_ptr, m, 3, stride_s3, N)) * w3
            y0 = ((y + xa) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t1 = g1 * _scan_same(S1_ptr, S1_ptr, m, stride_s1, 1, N, False)
            t2 = g2 * _scan_same(S2_ptr, S2_ptr, m, stride_s2, 2, N, False)
            t3 = g3 * _scan_same(S3_ptr, S3_ptr, m, stride_s3, 3, N, False)
            dx = g0 + g0 * w0 + t1 * w1 + t2 * w2 + t3 * w3
            tl.store(DX_ptr + m.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask_c & (m < N))
            dw0 += g0 * xa
            dw1 += t1 * xa
            dw2 += t2 * xa
            dw3 += t3 * xa
            dsc += go * y0
            g3 = g2
            g2 = g1
            g1 = g0
            xa = xb
            xb = xc
            xc = xd

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DSC_PART_ptr + pid_g.to(tl.int64) * C + cols, dsc, mask=mask_c)

    # ---- Part C (sr-35, sr35_static_sconv_kv.py lines 261-409): paired K/V static short conv forward, dual_u4
    @triton.jit
    def _sconv_kv_fwd_dual_u4_kernel(
        K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        OK_ptr, OV_ptr,
        stride_kn, stride_vn, stride_s1, stride_s2, stride_s3, stride_okn, stride_ovn,
        N, C, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        wk0 = tl.load(WK_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk1 = tl.load(WK_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk2 = tl.load(WK_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk3 = tl.load(WK_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wv0 = tl.load(WV_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv1 = tl.load(WV_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv2 = tl.load(WV_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv3 = tl.load(WV_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        start_n = pid_n * ROWS

        hm3 = start_n - 3
        vh3 = (start_n >= 3) & (hm3 < N)
        pm3 = tl.maximum(hm3, 0).to(tl.int64)
        km3 = tl.load(K_ptr + pm3 * stride_kn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32)
        vm3_h = tl.load(V_ptr + pm3 * stride_vn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32)

        hm2 = start_n - 2
        vh2 = (start_n >= 2) & (hm2 < N)
        pm2 = tl.maximum(hm2, 0).to(tl.int64)
        km2 = tl.load(K_ptr + pm2 * stride_kn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32)
        vm2_h = tl.load(V_ptr + pm2 * stride_vn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32)

        hm1 = start_n - 1
        vh1 = (start_n >= 1) & (hm1 < N)
        pm1 = tl.maximum(hm1, 0).to(tl.int64)
        km1 = tl.load(K_ptr + pm1 * stride_kn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32)
        vm1_h = tl.load(V_ptr + pm1 * stride_vn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32)

        for r in range(0, ROWS, 4):
            m0 = start_n + r
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            k0 = tl.load(K_ptr + p0 * stride_kn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            k1 = tl.load(K_ptr + p1 * stride_kn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            k2 = tl.load(K_ptr + p2 * stride_kn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            k3 = tl.load(K_ptr + p3 * stride_kn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            v0 = tl.load(V_ptr + p0 * stride_vn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            v1 = tl.load(V_ptr + p1 * stride_vn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            v2 = tl.load(V_ptr + p2 * stride_vn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            v3 = tl.load(V_ptr + p3 * stride_vn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + tl.maximum(m0 - 1, 0).to(tl.int64) * stride_s1, mask=vm0 & (m0 >= 1), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + tl.maximum(m0 - 2, 0).to(tl.int64) * stride_s2, mask=vm0 & (m0 >= 2), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + tl.maximum(m0 - 3, 0).to(tl.int64) * stride_s3, mask=vm0 & (m0 >= 3), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + tl.maximum(m1 - 1, 0).to(tl.int64) * stride_s1, mask=vm1 & (m1 >= 1), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + tl.maximum(m1 - 2, 0).to(tl.int64) * stride_s2, mask=vm1 & (m1 >= 2), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + tl.maximum(m1 - 3, 0).to(tl.int64) * stride_s3, mask=vm1 & (m1 >= 3), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + tl.maximum(m2 - 1, 0).to(tl.int64) * stride_s1, mask=vm2 & (m2 >= 1), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + tl.maximum(m2 - 2, 0).to(tl.int64) * stride_s2, mask=vm2 & (m2 >= 2), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + tl.maximum(m2 - 3, 0).to(tl.int64) * stride_s3, mask=vm2 & (m2 >= 3), other=0.0).to(tl.float32)

            s1_3 = tl.load(S1_ptr + tl.maximum(m3 - 1, 0).to(tl.int64) * stride_s1, mask=vm3 & (m3 >= 1), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + tl.maximum(m3 - 2, 0).to(tl.int64) * stride_s2, mask=vm3 & (m3 >= 2), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + tl.maximum(m3 - 3, 0).to(tl.int64) * stride_s3, mask=vm3 & (m3 >= 3), other=0.0).to(tl.float32)

            yk0 = k0 * wk0
            yk0 = yk0 + (km1 * s1_0) * wk1
            yk0 = yk0 + (km2 * s2_0) * wk2
            yk0 = yk0 + (km3 * s3_0) * wk3
            ok0 = (yk0 + k0) * inv_sqrt5

            yk1 = k1 * wk0
            yk1 = yk1 + (k0 * s1_1) * wk1
            yk1 = yk1 + (km1 * s2_1) * wk2
            yk1 = yk1 + (km2 * s3_1) * wk3
            ok1 = (yk1 + k1) * inv_sqrt5

            yk2 = k2 * wk0
            yk2 = yk2 + (k1 * s1_2) * wk1
            yk2 = yk2 + (k0 * s2_2) * wk2
            yk2 = yk2 + (km1 * s3_2) * wk3
            ok2 = (yk2 + k2) * inv_sqrt5

            yk3 = k3 * wk0
            yk3 = yk3 + (k2 * s1_3) * wk1
            yk3 = yk3 + (k1 * s2_3) * wk2
            yk3 = yk3 + (k0 * s3_3) * wk3
            ok3 = (yk3 + k3) * inv_sqrt5

            yv0 = v0 * wv0
            yv0 = yv0 + (vm1_h * s1_0) * wv1
            yv0 = yv0 + (vm2_h * s2_0) * wv2
            yv0 = yv0 + (vm3_h * s3_0) * wv3
            ov0 = (yv0 + v0) * inv_sqrt5

            yv1 = v1 * wv0
            yv1 = yv1 + (v0 * s1_1) * wv1
            yv1 = yv1 + (vm1_h * s2_1) * wv2
            yv1 = yv1 + (vm2_h * s3_1) * wv3
            ov1 = (yv1 + v1) * inv_sqrt5

            yv2 = v2 * wv0
            yv2 = yv2 + (v1 * s1_2) * wv1
            yv2 = yv2 + (v0 * s2_2) * wv2
            yv2 = yv2 + (vm1_h * s3_2) * wv3
            ov2 = (yv2 + v2) * inv_sqrt5

            yv3 = v3 * wv0
            yv3 = yv3 + (v2 * s1_3) * wv1
            yv3 = yv3 + (v1 * s2_3) * wv2
            yv3 = yv3 + (v0 * s3_3) * wv3
            ov3 = (yv3 + v3) * inv_sqrt5

            tl.store(OK_ptr + p0 * stride_okn + cols, ok0.to(OK_ptr.dtype.element_ty), mask=vm0 & mask_c)
            tl.store(OK_ptr + p1 * stride_okn + cols, ok1.to(OK_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(OK_ptr + p2 * stride_okn + cols, ok2.to(OK_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(OK_ptr + p3 * stride_okn + cols, ok3.to(OK_ptr.dtype.element_ty), mask=vm3 & mask_c)

            tl.store(OV_ptr + p0 * stride_ovn + cols, ov0.to(OV_ptr.dtype.element_ty), mask=vm0 & mask_c)
            tl.store(OV_ptr + p1 * stride_ovn + cols, ov1.to(OV_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(OV_ptr + p2 * stride_ovn + cols, ov2.to(OV_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(OV_ptr + p3 * stride_ovn + cols, ov3.to(OV_ptr.dtype.element_ty), mask=vm3 & mask_c)

            km3 = k1
            km2 = k2
            km1 = k3
            vm3_h = v1
            vm2_h = v2
            vm1_h = v3

    # ---- Part C (lines 506-656): paired K/V static short conv backward, split_u4
    @triton.jit
    def _sconv_kv_bwd_split_u4_kernel(
        DKY_ptr, DVY_ptr, K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        DK_ptr, DV_ptr, DW_KV_PART_ptr,
        stride_gkn, stride_gvn, stride_kn, stride_vn,
        stride_s1, stride_s2, stride_s3, stride_dkn, stride_dvn,
        N, C, grid_c, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_cb = tl.program_id(1)
        is_v = pid_cb >= grid_c
        pid_c = tl.where(is_v, pid_cb - grid_c, pid_cb)

        DY_ptr = tl.where(is_v, DVY_ptr, DKY_ptr)
        X_ptr = tl.where(is_v, V_ptr, K_ptr)
        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        DX_ptr = tl.where(is_v, DV_ptr, DK_ptr)
        stride_gn = tl.where(is_v, stride_gvn, stride_gkn)
        stride_xn = tl.where(is_v, stride_vn, stride_kn)
        stride_dxn = tl.where(is_v, stride_dvn, stride_dkn)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        start_n = pid_n * ROWS
        top_base = start_n + (ROWS - 4)

        h1 = start_n + ROWS
        vh1 = h1 < N
        gp1 = tl.load(
            DY_ptr + tl.minimum(h1, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh1 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h2 = start_n + ROWS + 1
        vh2 = h2 < N
        gp2 = tl.load(
            DY_ptr + tl.minimum(h2, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh2 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h3 = start_n + ROWS + 2
        vh3 = h3 < N
        gp3 = tl.load(
            DY_ptr + tl.minimum(h3, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh3 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        for b in range(0, ROWS // 4):
            m0 = top_base - b * 4
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            x0 = tl.load(X_ptr + p0 * stride_xn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + p1 * stride_xn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + p2 * stride_xn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + p3 * stride_xn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            g0 = tl.load(DY_ptr + p0 * stride_gn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g1 = tl.load(DY_ptr + p1 * stride_gn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g2 = tl.load(DY_ptr + p2 * stride_gn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g3 = tl.load(DY_ptr + p3 * stride_gn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

            s1_3 = tl.load(S1_ptr + p3 * stride_s1, mask=vm3 & ((m3 + 1) < N), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + p3 * stride_s2, mask=vm3 & ((m3 + 2) < N), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + p3 * stride_s3, mask=vm3 & ((m3 + 3) < N), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + p2 * stride_s1, mask=vm2 & ((m2 + 1) < N), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + p2 * stride_s2, mask=vm2 & ((m2 + 2) < N), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + p2 * stride_s3, mask=vm2 & ((m2 + 3) < N), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + p1 * stride_s1, mask=vm1 & ((m1 + 1) < N), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + p1 * stride_s2, mask=vm1 & ((m1 + 2) < N), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + p1 * stride_s3, mask=vm1 & ((m1 + 3) < N), other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + p0 * stride_s1, mask=vm0 & ((m0 + 1) < N), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + p0 * stride_s2, mask=vm0 & ((m0 + 2) < N), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + p0 * stride_s3, mask=vm0 & ((m0 + 3) < N), other=0.0).to(tl.float32)

            t1_3 = gp1 * s1_3
            t2_3 = gp2 * s2_3
            t3_3 = gp3 * s3_3
            dx3 = g3 + g3 * w0 + t1_3 * w1 + t2_3 * w2 + t3_3 * w3
            dw0 += g3 * x3
            dw1 += t1_3 * x3
            dw2 += t2_3 * x3
            dw3 += t3_3 * x3

            t1_2 = g3 * s1_2
            t2_2 = gp1 * s2_2
            t3_2 = gp2 * s3_2
            dx2 = g2 + g2 * w0 + t1_2 * w1 + t2_2 * w2 + t3_2 * w3
            dw0 += g2 * x2
            dw1 += t1_2 * x2
            dw2 += t2_2 * x2
            dw3 += t3_2 * x2

            t1_1 = g2 * s1_1
            t2_1 = g3 * s2_1
            t3_1 = gp1 * s3_1
            dx1 = g1 + g1 * w0 + t1_1 * w1 + t2_1 * w2 + t3_1 * w3
            dw0 += g1 * x1
            dw1 += t1_1 * x1
            dw2 += t2_1 * x1
            dw3 += t3_1 * x1

            t1_0 = g1 * s1_0
            t2_0 = g2 * s2_0
            t3_0 = g3 * s3_0
            dx0 = g0 + g0 * w0 + t1_0 * w1 + t2_0 * w2 + t3_0 * w3
            dw0 += g0 * x0
            dw1 += t1_0 * x0
            dw2 += t2_0 * x0
            dw3 += t3_0 * x0

            tl.store(DX_ptr + p3 * stride_dxn + cols, dx3.to(DX_ptr.dtype.element_ty), mask=vm3 & mask_c)
            tl.store(DX_ptr + p2 * stride_dxn + cols, dx2.to(DX_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(DX_ptr + p1 * stride_dxn + cols, dx1.to(DX_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(DX_ptr + p0 * stride_dxn + cols, dx0.to(DX_ptr.dtype.element_ty), mask=vm0 & mask_c)

            gp1 = g0
            gp2 = g1
            gp3 = g2

        slot_off = tl.where(is_v, 4, 0)
        base_dw = (pid_n.to(tl.int64) * 8 + slot_off) * C + cols
        tl.store(DW_KV_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)

    # ---- Part B (sr-24, inkling_sconv.py lines 198-319): loaders, dw/ddyn emit, forward scan body
    @triton.jit
    def _load_vec(Ptr, row, stride_n, cols, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(Ptr + rc * stride_n + cols, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_same(S_ptr, idx, stride_s, lag: tl.constexpr, N):
        v = (idx >= 0) & (idx + lag < N)
        ic = tl.maximum(idx, 0).to(tl.int64)
        return tl.load(S_ptr + ic * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_dyn_tap(DYN_ptr, row, stride_dn, h_base, tap: tl.constexpr, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(DYN_ptr + rc * stride_dn + h_base + tap, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _emit_dw_ddyn(
        g, x0, xm1, xm2, xm3, s1, s2, s3,
        dst0, dst1, dst2, dst3,
        DDYN_ptr, row, stride_ddn, h_base, k4, vr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        dw0 = g * x0
        dw1 = g * (xm1 * s1)
        dw2 = g * (xm2 * s2)
        dw3 = g * (xm3 * s3)

        dst0 += dw0
        dst1 += dw1
        dst2 += dw2
        dst3 += dw3

        if JOIN_SUM:
            dw4 = tl.reshape(tl.join(tl.join(dw0, dw2), tl.join(dw1, dw3)), [HD, 4])
            dd_row = tl.sum(dw4, axis=0)
        else:
            dd_row = tl.where(
                k4 == 0, tl.sum(dw0, axis=0),
                tl.where(
                    k4 == 1, tl.sum(dw1, axis=0),
                    tl.where(k4 == 2, tl.sum(dw2, axis=0), tl.sum(dw3, axis=0)),
                ),
            )
        tl.store(
            DDYN_ptr + row.to(tl.int64) * stride_ddn + h_base + k4,
            dd_row.to(DDYN_ptr.dtype.element_ty),
            mask=vr,
        )
        return dst0, dst1, dst2, dst3

    @triton.jit
    def _write_dsw(
        DSW_PART_ptr, pid_n, tap_base: tl.constexpr, n_taps_total: tl.constexpr,
        C, cols, dst0, dst1, dst2, dst3, ATOMIC_DSW: tl.constexpr,
    ):
        if ATOMIC_DSW:
            tl.atomic_add(DSW_PART_ptr + (tap_base + 0) * C + cols, dst0, sem="relaxed")
            tl.atomic_add(DSW_PART_ptr + (tap_base + 1) * C + cols, dst1, sem="relaxed")
            tl.atomic_add(DSW_PART_ptr + (tap_base + 2) * C + cols, dst2, sem="relaxed")
            tl.atomic_add(DSW_PART_ptr + (tap_base + 3) * C + cols, dst3, sem="relaxed")
        else:
            base_dsw = pid_n.to(tl.int64) * (n_taps_total * C) + tap_base * C + cols
            tl.store(DSW_PART_ptr + base_dsw + 0 * C, dst0)
            tl.store(DSW_PART_ptr + base_dsw + 1 * C, dst1)
            tl.store(DSW_PART_ptr + base_dsw + 2 * C, dst2)
            tl.store(DSW_PART_ptr + base_dsw + 3 * C, dst3)

    @triton.jit
    def _dyn_sconv_fwd_scan_body(
        pid_n, pid_h,
        X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_dn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        for blk in tl.range(0, ROWS // TILE_N):
            base_r = r0 + blk * TILE_N
            for sub in tl.static_range(0, TILE_N):
                r = base_r + sub
                vr = r < N
                x0 = _load_vec(X_ptr, r, stride_xn, cols, N)
                d0 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 0, N)
                d1 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 1, N)
                d2 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 2, N)
                d3 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 3, N)

                s1 = _load_same(S1_ptr, r - 1, stride_s1, 1, N)
                s2 = _load_same(S2_ptr, r - 2, stride_s2, 2, N)
                s3 = _load_same(S3_ptr, r - 3, stride_s3, 3, N)

                y = x0 * (st0 + d0)
                y = y + (xm1 * s1) * (st1 + d1)
                y = y + (xm2 * s2) * (st2 + d2)
                y = y + (xm3 * s3) * (st3 + d3)
                out = (y + x0) * inv_sqrt9
                tl.store(
                    OUT_ptr + r.to(tl.int64) * stride_on + cols,
                    out.to(OUT_ptr.dtype.element_ty),
                    mask=vr,
                )
                xm3 = xm2
                xm2 = xm1
                xm1 = x0

    # ---- Part B (lines 337-366): paired K/V dynamic short conv forward kernel
    @triton.jit
    def _dyn_sconv_kv_fwd_scan_kernel(
        KX_ptr, KDYN_ptr, KSW_ptr, KOUT_ptr,
        VX_ptr, VDYN_ptr, VSW_ptr, VOUT_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        stride_kxn, stride_kdn, stride_kon,
        stride_vxn, stride_vdn, stride_von,
        stride_s1, stride_s2, stride_s3,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = tl.program_id(2)
        if pid_kv == 0:
            _dyn_sconv_fwd_scan_body(
                pid_n, pid_h,
                KX_ptr, KDYN_ptr, KSW_ptr, S1_ptr, S2_ptr, S3_ptr, KOUT_ptr,
                stride_kxn, stride_kdn, stride_s1, stride_s2, stride_s3, stride_kon,
                N, C, inv_sqrt9, ROWS=ROWS, TILE_N=TILE_N, HD=HD,
            )
        else:
            _dyn_sconv_fwd_scan_body(
                pid_n, pid_h,
                VX_ptr, VDYN_ptr, VSW_ptr, S1_ptr, S2_ptr, S3_ptr, VOUT_ptr,
                stride_vxn, stride_vdn, stride_s1, stride_s2, stride_s3, stride_von,
                N, C, inv_sqrt9, ROWS=ROWS, TILE_N=TILE_N, HD=HD,
            )

    # ---- Part B (lines 368-477): backward scan body
    @triton.jit
    def _dyn_sconv_bwd_scan_body(
        pid_n, pid_h,
        GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DDYN_ptr, DSW_PART_ptr,
        stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
        stride_dxn, stride_ddn,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
        ATOMIC_DSW: tl.constexpr,
        TAP_BASE: tl.constexpr,
        N_TAPS_TOTAL: tl.constexpr,
    ):
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4
        k4 = tl.arange(0, 4)

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        g0 = _load_vec(GY_ptr, r0 + 0, stride_gn, cols, N) * inv_sqrt9
        gp1 = _load_vec(GY_ptr, r0 + 1, stride_gn, cols, N) * inv_sqrt9
        gp2 = _load_vec(GY_ptr, r0 + 2, stride_gn, cols, N) * inv_sqrt9

        d0_0 = _load_dyn_tap(DYN_ptr, r0 + 0, stride_dn, h_base, 0, N)
        dp1_0 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 0, N)
        dp1_1 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 1, N)
        dp2_0 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 0, N)
        dp2_1 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 1, N)
        dp2_2 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 2, N)

        s1_m1 = _load_same(S1_ptr, r0 - 1, stride_s1, 1, N)
        s2_m2 = _load_same(S2_ptr, r0 - 2, stride_s2, 2, N)
        s2_m1 = _load_same(S2_ptr, r0 - 1, stride_s2, 2, N)
        s3_m3 = _load_same(S3_ptr, r0 - 3, stride_s3, 3, N)
        s3_m2 = _load_same(S3_ptr, r0 - 2, stride_s3, 3, N)
        s3_m1 = _load_same(S3_ptr, r0 - 1, stride_s3, 3, N)

        dst0 = tl.zeros([HD], dtype=tl.float32)
        dst1 = tl.zeros([HD], dtype=tl.float32)
        dst2 = tl.zeros([HD], dtype=tl.float32)
        dst3 = tl.zeros([HD], dtype=tl.float32)

        for blk in tl.range(0, ROWS // TILE_N):
            base_r = r0 + blk * TILE_N
            for sub in tl.static_range(0, TILE_N):
                r = base_r + sub
                vr = r < N

                x0 = _load_vec(X_ptr, r, stride_xn, cols, N)
                gp3 = _load_vec(GY_ptr, r + 3, stride_gn, cols, N) * inv_sqrt9
                dp3_0 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 0, N)
                dp3_1 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 1, N)
                dp3_2 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 2, N)
                dp3_3 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 3, N)

                s1_0 = _load_same(S1_ptr, r, stride_s1, 1, N)
                s2_0 = _load_same(S2_ptr, r, stride_s2, 2, N)
                s3_0 = _load_same(S3_ptr, r, stride_s3, 3, N)

                dx = g0 + g0 * (st0 + d0_0)
                dx = dx + (gp1 * (st1 + dp1_1)) * s1_0
                dx = dx + (gp2 * (st2 + dp2_2)) * s2_0
                dx = dx + (gp3 * (st3 + dp3_3)) * s3_0
                tl.store(
                    DX_ptr + r.to(tl.int64) * stride_dxn + cols,
                    dx.to(DX_ptr.dtype.element_ty),
                    mask=vr,
                )

                dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
                    g0, x0, xm1, xm2, xm3, s1_m1, s2_m2, s3_m3,
                    dst0, dst1, dst2, dst3,
                    DDYN_ptr, r, stride_ddn, h_base, k4, vr,
                    HD=HD, JOIN_SUM=JOIN_SUM,
                )

                xm3 = xm2
                xm2 = xm1
                xm1 = x0
                g0 = gp1
                gp1 = gp2
                gp2 = gp3
                d0_0 = dp1_0
                dp1_0 = dp2_0
                dp1_1 = dp2_1
                dp2_0 = dp3_0
                dp2_1 = dp3_1
                dp2_2 = dp3_2
                s1_m1 = s1_0
                s2_m2 = s2_m1
                s2_m1 = s2_0
                s3_m3 = s3_m2
                s3_m2 = s3_m1
                s3_m1 = s3_0

        _write_dsw(
            DSW_PART_ptr, pid_n, TAP_BASE, N_TAPS_TOTAL,
            C, cols, dst0, dst1, dst2, dst3, ATOMIC_DSW=ATOMIC_DSW,
        )

    # ---- Part B (lines 503-542): paired K/V dynamic short conv backward kernel
    @triton.jit
    def _dyn_sconv_kv_bwd_scan_kernel(
        KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, KDX_ptr, KDDYN_ptr, KDSW_ptr,
        VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, VDX_ptr, VDDYN_ptr, VDSW_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        stride_kgn, stride_kxn, stride_kdn, stride_kdxn, stride_kddn,
        stride_vgn, stride_vxn, stride_vdn, stride_vdxn, stride_vddn,
        stride_s1, stride_s2, stride_s3,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
        ATOMIC_DSW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = tl.program_id(2)
        if pid_kv == 0:
            _dyn_sconv_bwd_scan_body(
                pid_n, pid_h,
                KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                KDX_ptr, KDDYN_ptr, KDSW_ptr,
                stride_kgn, stride_kxn, stride_kdn, stride_s1, stride_s2, stride_s3,
                stride_kdxn, stride_kddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, TILE_N=TILE_N, HD=HD, JOIN_SUM=JOIN_SUM, ATOMIC_DSW=ATOMIC_DSW,
                TAP_BASE=0, N_TAPS_TOTAL=4 if ATOMIC_DSW else 8,
            )
        else:
            _dyn_sconv_bwd_scan_body(
                pid_n, pid_h,
                VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                VDX_ptr, VDDYN_ptr, VDSW_ptr,
                stride_vgn, stride_vxn, stride_vdn, stride_s1, stride_s2, stride_s3,
                stride_vdxn, stride_vddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, TILE_N=TILE_N, HD=HD, JOIN_SUM=JOIN_SUM, ATOMIC_DSW=ATOMIC_DSW,
                TAP_BASE=0 if ATOMIC_DSW else 4, N_TAPS_TOTAL=4 if ATOMIC_DSW else 8,
            )



# ------------------------------------------------------------------------------------------------ common helpers
def _cuda(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or _INTERPRET)


def _nofuse():
    return {} if _INTERPRET else {"enable_fp_fusion": False}


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _mask_ptr(m: torch.Tensor, fallback: torch.Tensor):
    if m.numel() == 0:
        return fallback, 0
    m = m if m.dtype == torch.float32 else m.float()
    return m, int(m.stride(0))


# ------------------------------------------------------------------------------------------------ Part A
def _res_fwd(x, w3, same1, same2, same3, scale, residual, out_bf16: bool):
    """out = (residual.float() + y.float() * scale)[.bf16], or y.float() * scale without residual; y = static_sconv(x)."""
    N, C = x.shape
    out_dt = torch.bfloat16 if out_bf16 else torch.float32
    if N == 0 or C == 0 or not _cuda(x):
        y = _ISC.static_sconv_fwd_op(x, w3, same1, same2, same3)
        if residual is None:
            return (y.float() * scale.float()).to(out_dt)
        return (residual.float() + y.float() * scale.float()).to(out_dt)
    x2 = _prep_2d(x)
    r2 = x2 if residual is None else _prep_2d(residual)
    w_c = w3.reshape(4, C).contiguous()
    sc = scale.reshape(C).contiguous()
    out = torch.empty((N, C), dtype=out_dt, device=x.device)
    s1_p, st1 = _mask_ptr(same1, x2)
    s2_p, st2 = _mask_ptr(same2, x2)
    s3_p, st3 = _mask_ptr(same3, x2)
    bn, bc, nw, ns = RES_FWD_CFG
    _sconv_res_fwd_kernel[(triton.cdiv(N, bn), triton.cdiv(C, bc))](
        x2, w_c, s1_p, s2_p, s3_p, sc, r2, x2, out,
        x2.stride(0), st1, st2, st3, r2.stride(0), x2.stride(0), out.stride(0),
        N, C, _INV_SQRT5,
        EXACT_RN=not _INTERPRET, BLOCK_N=bn, BLOCK_C=bc, STORE_Y=False, HAS_RES=residual is not None,
        num_warps=nw, num_stages=ns,
    )
    return out


def _res_bwd(g_out, x, w3, same1, same2, same3, scale, dres_dtype):
    """(dx, dw, d_scale, d_res or None) with y recomputed from x; d_res = g_out.float().to(dres_dtype) if requested."""
    N, C = x.shape
    if N == 0 or C == 0 or not _cuda(x):
        y = _ISC.static_sconv_fwd_op(x, w3, same1, same2, same3)
        gf = g_out.float()
        d_scale = (gf * y.float()).sum(dim=0).to(scale.dtype).reshape(scale.shape)
        gy = (gf * scale.float()).to(x.dtype)
        dx, dw = _ISC.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
        return dx, dw, d_scale, (None if dres_dtype is None else gf.to(dres_dtype))
    x2, g2 = _prep_2d(x), _prep_2d(g_out)
    w_c = w3.reshape(4, C).contiguous()
    sc = scale.reshape(C).contiguous()
    s1_p, st1 = _mask_ptr(same1, x2)
    s2_p, st2 = _mask_ptr(same2, x2)
    s3_p, st3 = _mask_ptr(same3, x2)
    rows, bc, nw, ns = RES3_BWD_CFG.get(C, RES3_BWD_DEFAULT)
    grid_n = triton.cdiv(N, rows)
    dx = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x2.device)
    dsc_part = torch.empty((grid_n, C), dtype=torch.float32, device=x2.device)
    d_res = None if dres_dtype is None else torch.empty((N, C), dtype=dres_dtype, device=x2.device)
    dr = dx if d_res is None else d_res
    _sconv_res3_bwd_scan_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, sc, s1_p, s2_p, s3_p, dx, dw_part, dsc_part, dr,
        g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0), dr.stride(0),
        N, C, _INV_SQRT5,
        ROWS=rows, BLOCK_C=bc, WRITE_DRES=d_res is not None, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    d_scale = dsc_part.sum(dim=0).to(scale.dtype).reshape(scale.shape)
    return dx, dw, d_scale, (None if d_res is None else d_res.view(g_out.shape))


@torch.library.custom_op("ka4::sconv_res", mutates_args=())
def sconv_res_fwd_op(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
                     scale: torch.Tensor, residual: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    return _res_fwd(x, w3, same1, same2, same3, scale, residual, out_bf16)


@sconv_res_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale, residual, out_bf16):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32)


@torch.library.custom_op("ka4::sconv_res_bwd", mutates_args=())
def sconv_res_bwd_op(g_out: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor,
                     same3: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx, dw, d_scale, _ = _res_bwd(g_out, x, w3, same1, same2, same3, scale, None)
    return dx, dw, d_scale


@sconv_res_bwd_op.register_fake
def _(g_out, x, w3, same1, same2, same3, scale):
    return torch.empty_like(x), torch.empty_like(w3).contiguous(), torch.empty_like(scale)


@torch.library.custom_op("ka4::sconv_res_bwd_dres", mutates_args=())
def sconv_res_bwd_dres_op(g_out: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor,
                          same2: torch.Tensor, same3: torch.Tensor, scale: torch.Tensor,
                          res_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _res_bwd(g_out, x, w3, same1, same2, same3, scale, res_dtype)


@sconv_res_bwd_dres_op.register_fake
def _(g_out, x, w3, same1, same2, same3, scale, res_dtype):
    return (torch.empty_like(x), torch.empty_like(w3).contiguous(), torch.empty_like(scale),
            g_out.new_empty(g_out.shape, dtype=res_dtype))


def _setup_res(ctx, inputs, output):
    x, w3, same1, same2, same3, scale, residual, out_bf16 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3, scale)
    ctx.res_dtype = residual.dtype


def _backward_res(ctx, g_out):
    x, w3, same1, same2, same3, scale = ctx.saved_tensors
    if g_out.dtype == ctx.res_dtype:   # d_res is g_out itself
        dx, dw, d_scale = sconv_res_bwd_op(g_out, x, w3, same1, same2, same3, scale)
        return dx, dw, None, None, None, d_scale, g_out, None
    dx, dw, d_scale, d_res = sconv_res_bwd_dres_op(g_out, x, w3, same1, same2, same3, scale, ctx.res_dtype)
    return dx, dw, None, None, None, d_scale, d_res, None


sconv_res_fwd_op.register_autograd(_backward_res, setup_context=_setup_res)


@torch.library.custom_op("ka4::sconv_scale", mutates_args=())
def sconv_scale_fwd_op(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor,
                       same3: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _res_fwd(x, w3, same1, same2, same3, scale, None, False)


@sconv_scale_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale):
    return x.new_empty(x.shape, dtype=torch.float32)


def _setup_scale(ctx, inputs, output):
    x, w3, same1, same2, same3, scale = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3, scale)


def _backward_scale(ctx, g_out):
    x, w3, same1, same2, same3, scale = ctx.saved_tensors
    dx, dw, d_scale = sconv_res_bwd_op(g_out, x, w3, same1, same2, same3, scale)
    return dx, dw, None, None, None, d_scale


sconv_scale_fwd_op.register_autograd(_backward_scale, setup_context=_setup_scale)


def static_sconv_scale(x, w3, same1, same2, same3, scale) -> torch.Tensor:
    """`static_sconv(x).float() * scale.float()` (fp32); saves x, not the short-conv output."""
    return sconv_scale_fwd_op(x, w3, same1, same2, same3, scale)


def static_sconv_res(x, w3, same1, same2, same3, scale, residual, out_bf16: bool) -> torch.Tensor:
    """`(residual.float() + static_sconv(x).float() * scale.float())`, cast to bf16 if out_bf16 else fp32."""
    return sconv_res_fwd_op(x, w3, same1, same2, same3, scale, residual, bool(out_bf16))


# ------------------------------------------------------------------------------------------------ Part C
def _kv_fwd(k, v, wk, wv, same1, same2, same3):
    N, C = k.shape
    if N == 0 or C == 0 or not _cuda(k):
        return (_ISC.static_sconv_fwd_op(k, wk, same1, same2, same3),
                _ISC.static_sconv_fwd_op(v, wv, same1, same2, same3))
    if C < 16 or C % 16 != 0 or v.shape != k.shape:
        raise ValueError(f"static_sconv_kv: unsupported shapes k={tuple(k.shape)} v={tuple(v.shape)}")
    k2, v2 = _prep_2d(k), _prep_2d(v)
    wk_c, wv_c = wk.reshape(4, C).contiguous(), wv.reshape(4, C).contiguous()
    ok = torch.empty((N, C), dtype=k2.dtype, device=k2.device)
    ov = torch.empty((N, C), dtype=v2.dtype, device=v2.device)
    s1_p, st1 = _mask_ptr(same1, k2)
    s2_p, st2 = _mask_ptr(same2, k2)
    s3_p, st3 = _mask_ptr(same3, k2)
    rows, bc, nw = KV_FWD_CFG
    _sconv_kv_fwd_dual_u4_kernel[(triton.cdiv(N, rows), triton.cdiv(C, bc))](
        k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, ok, ov,
        k2.stride(0), v2.stride(0), st1, st2, st3, ok.stride(0), ov.stride(0),
        N, C, _INV_SQRT5,
        ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
    )
    return ok, ov


def _kv_bwd(gk, gv, k, v, wk, wv, same1, same2, same3):
    N, C = k.shape
    if N == 0 or C == 0 or not _cuda(k):
        dk, dwk = _ISC.static_sconv_bwd_op(gk, k, wk, same1, same2, same3)
        dv, dwv = _ISC.static_sconv_bwd_op(gv, v, wv, same1, same2, same3)
        return dk, dv, dwk, dwv
    gk2, gv2, k2, v2 = _prep_2d(gk), _prep_2d(gv), _prep_2d(k), _prep_2d(v)
    wk_c, wv_c = wk.reshape(4, C).contiguous(), wv.reshape(4, C).contiguous()
    dk = torch.empty((N, C), dtype=k2.dtype, device=k2.device)
    dv = torch.empty((N, C), dtype=v2.dtype, device=v2.device)
    s1_p, st1 = _mask_ptr(same1, k2)
    s2_p, st2 = _mask_ptr(same2, k2)
    s3_p, st3 = _mask_ptr(same3, k2)
    rows, bc, nw = KV_BWD_CFG
    grid_n, grid_c = triton.cdiv(N, rows), triton.cdiv(C, bc)
    part = torch.empty((grid_n, 8, C), dtype=torch.float32, device=k2.device)
    _sconv_kv_bwd_split_u4_kernel[(grid_n, 2 * grid_c)](
        gk2, gv2, k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, dk, dv, part,
        gk2.stride(0), gv2.stride(0), k2.stride(0), v2.stride(0),
        st1, st2, st3, dk.stride(0), dv.stride(0),
        N, C, grid_c, _INV_SQRT5,
        ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
    )
    s = part.sum(dim=0)
    return dk, dv, s[:4].reshape(wk.shape).to(wk.dtype).clone(), s[4:].reshape(wv.shape).to(wv.dtype).clone()


@torch.library.custom_op("ka4::sconv_kv", mutates_args=())
def sconv_kv_fwd_op(k: torch.Tensor, v: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, same1: torch.Tensor,
                    same2: torch.Tensor, same3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _kv_fwd(k, v, wk, wv, same1, same2, same3)


@sconv_kv_fwd_op.register_fake
def _(k, v, wk, wv, same1, same2, same3):
    return torch.empty_like(k), torch.empty_like(v)


@torch.library.custom_op("ka4::sconv_kv_bwd", mutates_args=())
def sconv_kv_bwd_op(gk: torch.Tensor, gv: torch.Tensor, k: torch.Tensor, v: torch.Tensor, wk: torch.Tensor,
                    wv: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor,
                    same3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _kv_bwd(gk.contiguous(), gv.contiguous(), k, v, wk, wv, same1, same2, same3)


@sconv_kv_bwd_op.register_fake
def _(gk, gv, k, v, wk, wv, same1, same2, same3):
    return torch.empty_like(k), torch.empty_like(v), torch.empty_like(wk).contiguous(), torch.empty_like(wv).contiguous()


def _setup_kv(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward_kv(ctx, gk, gv):
    k, v, wk, wv, same1, same2, same3 = ctx.saved_tensors
    dk, dv, dwk, dwv = sconv_kv_bwd_op(gk, gv, k, v, wk, wv, same1, same2, same3)
    return dk, dv, dwk, dwv, None, None, None


sconv_kv_fwd_op.register_autograd(_backward_kv, setup_context=_setup_kv)


def static_sconv_kv(k, v, wk, wv, same1, same2, same3):
    """(static_sconv(k, wk), static_sconv(v, wv)) in one kernel."""
    return sconv_kv_fwd_op(k, v, wk, wv, same1, same2, same3)


# ------------------------------------------------------------------------------------------------ Part B
def _dyn_ok(x: torch.Tensor, C: int, KV: int) -> bool:
    return _cuda(x) and KV > 0 and C % KV == 0 and (C // KV) in _DYN_HDS


def _dyn_fwd(k_all, k_sw, v_all, v_sw, same1, same2, same3, KV: int):
    N, tot = k_all.shape
    C = tot - 4 * KV
    if N == 0 or not _dyn_ok(k_all, C, KV):
        outs = []
        for a, sw in ((k_all, k_sw), (v_all, v_sw)):
            dyn_w = a[:, C:].float().reshape(N, KV, 1, 4).contiguous()
            outs.append(_LIVE_DYN.dyn_sconv_fwd(a[:, :C].contiguous(), dyn_w, sw, same1, same2, same3, KV))
        return outs[0], outs[1]
    hd = C // KV
    ka, va = _prep_2d(k_all), _prep_2d(v_all)
    kx2, kd2, vx2, vd2 = ka[:, :C], ka[:, C:], va[:, :C], va[:, C:]
    ksw, vsw = k_sw.reshape(4, C).contiguous(), v_sw.reshape(4, C).contiguous()
    s1_p, st1 = _mask_ptr(same1, kx2)
    s2_p, st2 = _mask_ptr(same2, kx2)
    s3_p, st3 = _mask_ptr(same3, kx2)
    kout = torch.empty((N, C), dtype=ka.dtype, device=ka.device)
    vout = torch.empty((N, C), dtype=va.dtype, device=va.device)
    rows, tile_n, nw, ns = DYN_FWD_CFG
    _dyn_sconv_kv_fwd_scan_kernel[(triton.cdiv(N, rows), KV, 2)](
        kx2, kd2, ksw, kout, vx2, vd2, vsw, vout, s1_p, s2_p, s3_p,
        kx2.stride(0), kd2.stride(0), kout.stride(0), vx2.stride(0), vd2.stride(0), vout.stride(0),
        st1, st2, st3, N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=tile_n, HD=hd, num_warps=nw, num_stages=ns, **_nofuse(),
    )
    return kout, vout


def _dyn_bwd(kgy, k_all, k_sw, vgy, v_all, v_sw, same1, same2, same3, KV: int):
    N, tot = k_all.shape
    C = tot - 4 * KV
    if N == 0 or not _dyn_ok(k_all, C, KV):
        res = []
        for g, a, sw in ((kgy, k_all, k_sw), (vgy, v_all, v_sw)):
            dyn_w = a[:, C:].float().reshape(N, KV, 1, 4).contiguous()
            dx, d_dyn, d_st = _LIVE_DYN.dyn_sconv_bwd(g.contiguous(), a[:, :C].contiguous(), dyn_w, sw,
                                                      same1, same2, same3, KV)
            res.append((torch.cat((dx, d_dyn.reshape(N, 4 * KV).to(a.dtype)), dim=1), d_st))
        return res[0][0], res[0][1], res[1][0], res[1][1]
    hd = C // KV
    kg2, vg2 = _prep_2d(kgy), _prep_2d(vgy)
    ka, va = _prep_2d(k_all), _prep_2d(v_all)
    kx2, kd2, vx2, vd2 = ka[:, :C], ka[:, C:], va[:, :C], va[:, C:]
    ksw, vsw = k_sw.reshape(4, C).contiguous(), v_sw.reshape(4, C).contiguous()
    s1_p, st1 = _mask_ptr(same1, kx2)
    s2_p, st2 = _mask_ptr(same2, kx2)
    s3_p, st3 = _mask_ptr(same3, kx2)
    rows, tile_n, nw, ns = DYN_BWD_CFG
    n_chunks = triton.cdiv(N, rows)
    dk_all = torch.empty((N, tot), dtype=ka.dtype, device=ka.device)
    dv_all = torch.empty((N, tot), dtype=va.dtype, device=va.device)
    kdx, kdd, vdx, vdd = dk_all[:, :C], dk_all[:, C:], dv_all[:, :C], dv_all[:, C:]
    part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=ka.device)
    _dyn_sconv_kv_bwd_scan_kernel[(n_chunks, KV, 2)](
        kg2, kx2, kd2, ksw, kdx, kdd, part,
        vg2, vx2, vd2, vsw, vdx, vdd, part,
        s1_p, s2_p, s3_p,
        kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kdd.stride(0),
        vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vdd.stride(0),
        st1, st2, st3, N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=tile_n, HD=hd, JOIN_SUM=1 if nw > 1 else 0, ATOMIC_DSW=0,
        num_warps=nw, num_stages=ns, **_nofuse(),
    )
    s = part.sum(dim=0)
    return (dk_all, s[:4].reshape(k_sw.shape).to(k_sw.dtype).clone(),
            dv_all, s[4:].reshape(v_sw.shape).to(v_sw.dtype).clone())


@torch.library.custom_op("ka4::dyn_sconv_kv_packed", mutates_args=())
def dyn_kv_packed_fwd_op(k_all: torch.Tensor, k_sw: torch.Tensor, v_all: torch.Tensor, v_sw: torch.Tensor,
                         same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
                         num_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _dyn_fwd(k_all, k_sw, v_all, v_sw, same1, same2, same3, num_heads)


@dyn_kv_packed_fwd_op.register_fake
def _(k_all, k_sw, v_all, v_sw, same1, same2, same3, num_heads):
    N, tot = k_all.shape
    C = tot - 4 * num_heads
    return k_all.new_empty((N, C)), v_all.new_empty((N, C))


@torch.library.custom_op("ka4::dyn_sconv_kv_packed_bwd", mutates_args=())
def dyn_kv_packed_bwd_op(kgy: torch.Tensor, k_all: torch.Tensor, k_sw: torch.Tensor, vgy: torch.Tensor,
                         v_all: torch.Tensor, v_sw: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor,
                         same3: torch.Tensor,
                         num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dyn_bwd(kgy, k_all, k_sw, vgy, v_all, v_sw, same1, same2, same3, num_heads)


@dyn_kv_packed_bwd_op.register_fake
def _(kgy, k_all, k_sw, vgy, v_all, v_sw, same1, same2, same3, num_heads):
    return (torch.empty_like(k_all).contiguous(), torch.empty_like(k_sw).contiguous(),
            torch.empty_like(v_all).contiguous(), torch.empty_like(v_sw).contiguous())


def _setup_dyn(ctx, inputs, output):
    k_all, k_sw, v_all, v_sw, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(k_all, k_sw, v_all, v_sw, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward_dyn(ctx, kgy, vgy):
    k_all, k_sw, v_all, v_sw, same1, same2, same3 = ctx.saved_tensors
    dk_all, dks, dv_all, dvs = dyn_kv_packed_bwd_op(kgy, k_all, k_sw, vgy, v_all, v_sw, same1, same2, same3,
                                                   ctx.num_heads)
    return dk_all, dks, dv_all, dvs, None, None, None, None


dyn_kv_packed_fwd_op.register_autograd(_backward_dyn, setup_context=_setup_dyn)


def dynamic_sconv_kv_proj(k_in, wk, k_static_w, k_wproj, v_in, wv, v_static_w, v_wproj, same1, same2, same3, KV):
    """(dynamic_sconv(k_in @ wk.T, k_in, ...), dynamic_sconv(v_in @ wv.T, v_in, ...)) with one GEMM per K and V."""
    dt = torch.bfloat16 if k_in.is_cuda else k_in.dtype
    ki = k_in if k_in.dtype == dt else k_in.to(dt)
    vi = v_in if v_in.dtype == dt else v_in.to(dt)
    k_all = F.linear(ki, torch.cat((wk.to(dt), k_wproj.to(dt)), dim=0))
    v_all = F.linear(vi, torch.cat((wv.to(dt), v_wproj.to(dt)), dim=0))
    return dyn_kv_packed_fwd_op(k_all, k_static_w, v_all, v_static_w, same1, same2, same3, int(KV))


# ------------------------------------------------------------------------------------------------ pre-attention
def make_pre_fns(M):
    """A4 versions of `model._sliding_attn_pre` (Part C) and `model._full_attn_pre` (Part B), same signatures."""

    def sliding_pre(q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale,
                    same1, same2, same3, H, KV, hd, d_rel, qk_clip, rel_clip, eps):
        N = q_in.shape[0]
        dt = q_in.dtype
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        k_conv, v_conv = static_sconv_kv(k_raw, v_raw, k_sconv_w, v_sconv_w, same1, same2, same3)
        k = M.l2_clip(k_conv.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv.view(N, KV, hd), eps).to(dt)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    def full_pre(q_in, k_in, v_in, wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj, wsink, wrel,
                 rel_scale, log_scale, same1, same2, same3, H, KV, hd, d_rel, qk_clip, rel_clip, eps):
        N = q_in.shape[0]
        dt = q_in.dtype
        ls = log_scale[:, None, None]
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = (M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        k_conv, v_conv = dynamic_sconv_kv_proj(k_in, wk, k_static_w, k_wproj, v_in, wv, v_static_w, v_wproj,
                                               same1, same2, same3, KV)
        k = M.l2_clip(k_conv.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv.view(N, KV, hd), eps).to(dt)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = (M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
        return q, k, v, rel_states, sinks

    return sliding_pre, full_pre


SLIDE_PRE = None
FULL_PRE = None


def setup(M, compile_fns: bool, **kw) -> None:
    """Build the A4 pre-attention functions; compile them as `model.compile_blocks()` does when compile_fns."""
    global SLIDE_PRE, FULL_PRE
    s, f = make_pre_fns(M)
    if compile_fns:
        s, f = torch.compile(s, **kw), torch.compile(f, **kw)
    SLIDE_PRE, FULL_PRE = s, f
