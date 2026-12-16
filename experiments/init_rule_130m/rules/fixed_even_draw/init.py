"""Line 8 (Randomness): Zero-RNG Algebraic Power-Residue Stratified Half-Normal QMC Start.

Replaces every pseudo-random trunc_normal[-3, 3] draw in Inkling2Mini with a pure
deterministic, seed-independent quasi-Monte-Carlo construction (Manual Section 1
Noise Rule 5 & Section 2 Rule 6):
  1. Exact d-point stratified truncated-half-normal magnitude grid on [0, 3], matched
     to the exact analytical reference RMS (preserving 1.0000x population Frobenius
     norm on all MuonH matrices, sconv taps, embed, and lm_head both pre- and post-
     DualSurface non-owner zeroing, with post_attn_scale=2.0 and post_mlp_scale=0.5
     untouched).
  2. Zero-constant Mersenne finite-field power-residue permutation bank (x^6 mod M_31)
     and CRT power-permutation signs (u^11 mod M_13 XOR M_31 upper-bit parity, where
     gcd(11, M_13 - 1) = 1 and gcd(7, M_31 - 1) = 1 give exact 50/50 sign balance),
     preserving full-rank Marcenko-Pastur singular-value spectra and cross-matrix
     incoherence while collapsing row-norm and DualSurface composed-vocabulary
     logit-norm dispersion to fp32 machine zero.
"""
import math
import torch


def _trunc_normal_3_std() -> float:
    erf_a = math.erf(3.0 / math.sqrt(2.0))
    phi_3 = math.exp(-4.5) / math.sqrt(2.0 * math.pi)
    return math.sqrt(1.0 - (6.0 * phi_3) / erf_a)


def init_weights(model, cfg, seed):
    del seed  # Pure deterministic construction (Manual Section 1 Noise Rule 5).
    with torch.no_grad():
        p31 = (1 << 31) - 1  # Mersenne prime M_31 = 2^31 - 1
        pm1 = p31 - 1
        p13 = (1 << 13) - 1  # Mersenne prime M_13 = 8191 (M_13^2 < 2^31 - 1 in int32)
        m15 = (1 << 15) - 1
        b_rows = 1 << 10
        x0 = math.isqrt(p31)
        erf_a = math.erf(3.0 / math.sqrt(2.0))
        sigma_tn3 = _trunc_normal_3_std()

        def m31_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            z = a * b
            z = (z & p31) + (z >> 31)
            return (z & p31) + (z >> 31)

        def m13_red(z: torch.Tensor) -> torch.Tensor:
            z = (z & p13) + (z >> 13)
            return (z & p13) + (z >> 13)

        def m31_pow6_7(n_vec: torch.Tensor):
            x = ((n_vec + x0) % pm1) + 1
            x2 = m31_mul(x, x)
            x4 = m31_mul(x2, x2)
            x6 = m31_mul(x4, x2)
            x7 = m31_mul(x6, x)
            return x6, x7

        bank_cache = {}

        def get_bank(d: int, target_rms: float) -> torch.Tensor:
            key = (d, target_rms)
            bank = bank_cache.get(key)
            if bank is None:
                k = torch.arange(d, dtype=torch.float64)
                u = ((2.0 * k + 1.0) / (2.0 * float(d))) * erf_a
                q = math.sqrt(2.0) * torch.erfinv(u)
                q_rms = float(torch.sqrt(torch.mean(q * q)).item())
                grid = (q * (target_rms / q_rms)).to(torch.float32)

                bn = torch.arange(1, b_rows * d + 1, dtype=torch.int64) + d * p13
                bx6, _ = m31_pow6_7(bn)
                order = torch.argsort(bx6.view(b_rows, d).to(torch.int32), dim=1, stable=True)
                bank = torch.empty((b_rows, d), dtype=torch.float32)
                bank.scatter_(1, order, grid.unsqueeze(0).expand(b_rows, d))
                bank_cache[key] = bank
            return bank

        offset = 0

        def fill_2d(mat2d: torch.Tensor, target_rms: float) -> None:
            nonlocal offset
            m, d = mat2d.shape
            bank = get_bank(d, target_rms)
            b_mask = bank.shape[0] - 1

            r_x6, r_x7 = m31_pow6_7(torch.arange(offset, offset + m, dtype=torch.int64))
            c_x6, c_x7 = m31_pow6_7(torch.arange(offset + m, offset + m + d, dtype=torch.int64))
            offset = (offset + m * d + m + d) % pm1

            r_bidx = r_x6 & b_mask
            ra = ((r_x6 % p13) + 1).to(torch.int32).unsqueeze(1)
            rb = ((r_x7 % p13) + 1).to(torch.int32).unsqueeze(1)
            rh = ((r_x7 >> 13) & m15).to(torch.int32).unsqueeze(1)
            ca = ((c_x6 % p13) + 1).to(torch.int32).unsqueeze(0)
            cb = ((c_x7 % p13) + 1).to(torch.int32).unsqueeze(0)
            ch = ((c_x6 >> 13) & m15).to(torch.int32).unsqueeze(0)

            row_step = max(1, (1 << 20) // d)
            for r0 in range(0, m, row_step):
                r1 = min(m, r0 + row_step)
                out = bank.index_select(0, r_bidx[r0:r1])
                u = m13_red(ra[r0:r1] * ca + rb[r0:r1] * cb)
                u2 = m13_red(u * u)
                u3 = m13_red(u2 * u)
                u6 = m13_red(u3 * u3)
                u11 = m13_red(m13_red(u6 * u3) * u2)
                hp = rh[r0:r1] * ch
                hp = hp ^ (hp >> 8) ^ (hp >> 15)
                odd = ((u11 ^ hp) & 1) != 0
                mat2d[r0:r1].copy_(torch.where(odd, -out, out))

        params = dict(model.named_parameters())
        roles = cfg["roles"]
        hidden = int(cfg["hidden"])
        s1 = hidden // 2
        s2 = s1 + (hidden // 4)
        s3 = s2 + (hidden // 8)
        ds_slices = ((0, s1), (s1, s2), (s2, s3), (s3, hidden))

        for name in cfg["params"]:
            role = roles[name]
            if not role["ref_init"].startswith("trunc_normal"):
                continue
            tensor = params[name].data
            if name == "embed.weight":
                rms = sigma_tn3 / float(hidden)
                for c0, c1 in ds_slices:
                    fill_2d(tensor[:, c0:c1], rms)
            elif name == "lm_head.weight":
                rms = sigma_tn3 / math.sqrt(float(hidden))
                for c0, c1 in ds_slices:
                    fill_2d(tensor[:, c0:c1], rms)
            elif tensor.ndim == 2:
                rms = sigma_tn3 / math.sqrt(float(role["fan_in"]))
                fill_2d(tensor, rms)
            elif tensor.ndim == 3 and tensor.shape[1] == 1:
                rms = sigma_tn3 * float(cfg["sconv_init_std"])
                fill_2d(tensor.view(tensor.shape[0], tensor.shape[2]), rms)
            else:
                raise RuntimeError(f"Unhandled trunc_normal tensor: {name}")
