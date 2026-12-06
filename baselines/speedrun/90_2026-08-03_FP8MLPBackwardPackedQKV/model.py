"""SWE-PreTrain scoring interface for speedrun #90 (2026-08-03_FP8MLPBackwardPackedQKV, 32K context lock).

load(out, device) -> swe_pretrain_common.Model. Plain-PyTorch transcription of GPT.forward in eval mode (self.training False)
so it runs on CPU and on any GPU without FA3 or custom Triton kernels.
"""
import math
import os

import torch
import torch.nn.functional as F

from swe_pretrain_common import BOS, EOS, CONTEXT_32K, Model, chunked_logits, load_ckpt, pack_chunk_doc_ids

PAIRED_HEAD_LAYERS = (0, 2, 5, 9)
CACHE_LAYERS = (3, 7)
ATTN_GATE_LAYERS = frozenset((3, 10))
DC_LAYERS = frozenset((10,))
KEY_OFFSET_LAYERS = frozenset((3, 10))
QK_EPS = 1.1920928955078125e-7
DC_WINDOW = 112

CONTEXT = int(os.environ.get("SWE_PRETRAIN_CONTEXT", str(CONTEXT_32K)))


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def bigram_hash(x, bg_vocab_size):
    mod = bg_vocab_size - 1
    out = x.to(torch.int32).clone()
    out[0] = mod
    if out.numel() > 1:
        # SWE-PreTrain: hash (mod, x[1]) at position 1 to match get_bigram_hash in train.py
        out[1:] = torch.bitwise_xor(36313 * out[1:], 27191 * out[:-1]) % mod
    return out.to(torch.int64)


def yarn_factors(angular_freq, T, paired, device):
    f = torch.tensor(angular_freq, dtype=torch.float32, device=device)
    t = torch.arange(0, T, dtype=torch.float32, device=device)
    if not paired:
        theta = torch.outer(t, f)
    else:
        theta = torch.cat((torch.outer(2 * t, f), torch.outer(2 * t + 1, f)), dim=-1)
    f1 = theta.cos().to(torch.bfloat16)
    f2 = theta.sin().to(torch.bfloat16)
    f2[..., 1::2] *= -1
    return f1, f2


def _qk_norm_rope(qk, f1, f2, num_heads, paired, key_offset):
    """QKNormRoPEPad (without zero-padding): qk [T, 2H, d] -> q, k [T, H, d] (or [2T, H/2, d] when paired)."""
    T, H2, d = qk.shape
    x = qk.float()
    xf = x.view(T, H2, d // 2, 2).flip(-1).reshape(T, H2, d)
    rstd = torch.rsqrt((x * x).sum(-1, keepdim=True) / d + QK_EPS)
    n, nf = x * rstd, xf * rstd
    if paired:
        par = (torch.arange(H2, device=qk.device) % num_heads) % 2
        F1 = torch.stack([f1[:, :d], f1[:, d:]], 1)[:, par]
        F2 = torch.stack([f2[:, :d], f2[:, d:]], 1)[:, par]
    else:
        F1, F2 = f1[:, None, :d], f2[:, None, :d]
    y = F1.float() * n + F2.float() * nf
    if key_offset:
        rot = d // 2
        prev = torch.cat([n[:1], n[:-1]], 0)
        yk = y[:, num_heads:].clone()
        yk[1:, :, rot:] = prev[1:, num_heads:, rot:]
        y = torch.cat([y[:, :num_heads], yk], 1)
    y = y.to(qk.dtype)
    q, k = y[:, :num_heads], y[:, num_heads:]
    if paired:
        q = q.reshape(T, 2, num_heads // 2, d).reshape(2 * T, num_heads // 2, d)
        k = k.reshape(T, 2, num_heads // 2, d).reshape(2 * T, num_heads // 2, d)
    return q, k


def _attention(q, k, v, window, scale, doc):
    """SDPA over q, k [T, H, d_qk], v [T, H, d_v]; pads q, k to d_v when d_qk < d_v."""
    T = q.shape[0]
    pad = v.shape[-1] - q.shape[-1]
    if pad > 0:
        q = F.pad(q, (0, pad))
        k = F.pad(k, (0, pad))
    i = torch.arange(T, device=q.device, dtype=torch.int32)
    m = i[None, :] <= i[:, None]
    if window < T - 1:
        m = m & (i[:, None] - i[None, :] <= window)
    if doc is not None:
        m = m & (doc[:, None] == doc[None, :])
    y = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        attn_mask=m, scale=scale,
    )
    return y[0].transpose(0, 1)


def _dc_correction(base_out, q, k, v, dc_w, scale, doc, window=DC_WINDOW):
    """Plain-PyTorch transcription of dc_attention_postonly_nodd_correction_add_base_triton (window=112)."""
    T, H, _ = q.shape
    dc_w1, dc_w2 = dc_w
    post_w1 = F.rms_norm(dc_w1.float(), (H,), eps=1.0e-6).to(base_out.dtype)[0].float()
    post_w2 = dc_w2.to(base_out.dtype)[0].float()
    out = torch.empty_like(base_out)
    blk = 256
    for s in range(0, T, blk):
        e = min(s + blk, T)
        ks = max(0, s - window + 1)
        qi = torch.arange(s, e, device=q.device, dtype=torch.int32)
        ki = torch.arange(ks, e, device=q.device, dtype=torch.int32)
        rel = qi[:, None] - ki[None, :]
        valid = (rel >= 0) & (rel < window)
        if doc is not None:
            valid = valid & (doc[qi.long()][:, None] == doc[ki.long()][None, :])
        q_blk = q[s:e].float().permute(1, 0, 2)
        k_blk = k[ks:e].float().permute(1, 0, 2)
        scores = torch.bmm(q_blk, k_blk.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[None], -float("inf"))
        probs = torch.softmax(scores, dim=-1)
        w1_blk = post_w1[s:e].transpose(0, 1)[:, :, None]
        a_acc = (w1_blk * probs).sum(dim=0)
        corr_w = (post_w2[s:e].transpose(0, 1)[:, :, None] * a_acc[None]).to(v.dtype)
        v_blk = v[ks:e].permute(1, 0, 2)
        corr = torch.bmm(corr_w.float(), v_blk.float()).permute(1, 0, 2)
        out[s:e] = (base_out[s:e].float() + corr).to(base_out.dtype)
    return out


class Record90Ref:
    def __init__(self, sd, meta, device, fp32_softcap=False):
        self.d = device
        self.P = sd
        self.meta = meta
        self.V = meta["vocab_size"]
        self.L = meta["num_layers"]
        self.H = meta["num_heads"]
        self.hd = meta["head_dim"]
        self.qk_dim = meta["qk_dim"]
        self.dim = meta["model_dim"]
        self.bgV = meta["bigram_vocab_size"]
        self.bg_dim = meta["bigram_dim"]
        self.ws_short = meta["ws_short"]
        self.ws_long = meta["ws_long"]
        self.yarn = meta["yarn"]
        self.fp32_softcap = fp32_softcap
        self._fcache = {}

    def factors(self, name, T):
        key = (name, T)
        if key not in self._fcache:
            y = self.yarn[name]
            self._fcache = {k: v for k, v in self._fcache.items() if k[0] != name}
            self._fcache[key] = yarn_factors(y["angular_freq"], T, y["paired"], self.d)
        return self._fcache[key]

    def mudd(self, x, idx, num_coef):
        P = self.P
        h = F.gelu(F.linear(x, P["mudd_w1"][idx].type_as(x)))
        y = (F.linear(h, P["mudd_w2"][idx, :num_coef].type_as(x)) + P["mudd_b2"][idx, :num_coef].type_as(x)) * 0.1
        return y.split(1, dim=-1)

    def mudd_gate(self, x, idx, num_coef):
        P = self.P
        h = F.gelu(F.linear(x, P["mudd_gate_w1"][idx].type_as(x)))
        scale = P["_mudd_gate_scale"].type_as(x)
        return (F.linear(h, P["mudd_gate_w2"][idx, :num_coef].type_as(x)) + P["mudd_gate_b2"][idx, :num_coef].type_as(x)) * scale

    def attn(self, i, x, qk_w, v_w, o_w, sa, window, yarn_name, key_offset, attn_gate_w, aux_v, xsa_alpha, dc_w, doc):
        B, T = x.size(0), x.size(1)
        H, hd, qk_dim = self.H, self.hd, self.qk_dim
        paired = i in PAIRED_HEAD_LAYERS
        qk_proj_dim = 2 * H * qk_dim
        hdim = H * hd
        f1, f2 = self.factors(yarn_name, T)
        scale = self.yarn[yarn_name]["attn_scale"]

        qkv_w = sa[0] * torch.cat((qk_w, v_w), dim=0).type_as(x)
        qkv = F.linear(x, qkv_w)
        qk, v = qkv.split((qk_proj_dim, hdim), dim=-1)
        qk = qk.view(B, T, 2 * H, qk_dim)
        v = v.view(B, T, H, hd)
        q, k = _qk_norm_rope(qk[0], f1, f2, H, paired, key_offset)
        if not paired:
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            y = _attention(q, k, v[0], window, scale, doc)
            if dc_w is not None:
                y = _dc_correction(y, q, k, v[0], dc_w, scale, doc)
            y = y.view(B, T, H, hd)
        else:
            v = v.reshape(B, T * 2, H // 2, hd)
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            doc2 = doc.repeat_interleave(2) if doc is not None else None
            y = _attention(q, k, v[0], 2 * window, scale, doc2).reshape(B, T, H, hd)

        if xsa_alpha is not None and not paired:
            dot = (y * v).sum(-1, keepdim=True)
            denom = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
            alpha = torch.tanh(xsa_alpha).type_as(y).view(B, T, H, 1)
            y = y - alpha * (dot / denom) * v
        if attn_gate_w is not None:
            y = y * attn_gate_w.type_as(y).view(B, T, H, 1)
        y = y.contiguous().view(B, T, hdim)
        return y @ (sa[1] * o_w.type_as(y))

    @staticmethod
    def mlp(x, fc, proj):
        pre = x @ fc.type_as(x).T
        post = F.relu(pre).square()
        return post @ proj.type_as(x)

    @torch.no_grad()
    def hidden(self, ids, doc=None):
        P, H, hd, L = self.P, self.H, self.hd, self.L
        T = ids.numel()
        if doc is None:
            doc = pack_chunk_doc_ids(ids)
        num_attn_layers = L - 1
        num_qk_groups = num_attn_layers * 2 * (H // 2)

        sa_lambdas = P["scalars"][: 2 * L].view(-1, 2)
        smear_lambda = P["scalars"][2 * L]
        skip_lambda = P["scalars"][2 * L + 1]
        resid_attn = P["resid_lambdas"][:, 0].bfloat16().unbind(0)
        resid_mlp = P["resid_lambdas"][:, 1].bfloat16().unbind(0)
        post_attn = P["post_lambdas"][:, 0].bfloat16().unbind(0)
        post_mlp = P["post_lambdas"][:, 1].bfloat16().unbind(0)

        veg = P["ve_gate_bank"].unbind(0)
        ve_gates = [None, veg[0], veg[1]] + [None] * (L - 6) + [veg[2], veg[3], veg[4]]
        attn_gates = [None] * L
        dc_weights = [None] * L
        xsa_alphas = [None] * L
        x0_gates = [None] * L
        bigram_gates = [None] * L

        qk_per_layer = P["qk_bank"][:num_qk_groups].view(num_attn_layers, -1, P["qk_bank"].shape[-1]).unbind(0)
        vo_all = P["vo_bank"][:num_attn_layers * 2].unbind(0)
        v_per_layer, o_per_layer = vo_all[0::2], vo_all[1::2]
        mlp_all = P["mlp_bank"].flatten(0, 1).unbind(0)
        mlp_fcs, mlp_projs = mlp_all[0::2], mlp_all[1::2]

        bm_sizes = [self.ws_short, self.ws_short, self.ws_short, self.ws_long, self.ws_short, self.ws_short, None,
                    self.ws_short, self.ws_short, self.ws_short, self.ws_long]
        key_offset = [i in KEY_OFFSET_LAYERS for i in range(L)]

        x = P["embed.weight"][ids]
        sign_idx = torch.zeros_like(ids)
        if T > 1:
            sign_idx[1:] = (ids[:-1] ^ ids[1:]) % P["bigram_sign_table"].shape[0]
        bg_ids = bigram_hash(ids, self.bgV)
        x0_bigram = (P["bigram_embed.weight"][bg_ids] * P["bigram_sign_table"][sign_idx])[None]

        g = P["value_embeds"].view(5, self.V, -1)[:, ids]
        ve = [None, g[0], g[1]] + [None] * (L - 6) + [g[2], g[3], g[4]]

        smear_gate_out = smear_lambda * torch.sigmoid(F.linear(x[1:, :12], P["smear_gate.weight"].type_as(x)))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        pre_gate = self.mudd_gate(x0, 0, 26)
        xsa_alphas[1], xsa_alphas[3], attn_gates[3] = pre_gate[..., 0:6], pre_gate[..., 6:12], pre_gate[..., 12:18]
        for layer, off in zip((0, 1, 2, 3), range(18, 26, 2)):
            x0_gates[layer], bigram_gates[layer] = pre_gate[..., off:off + 1], pre_gate[..., off + 1:off + 2]

        x = x0.clone()
        x[..., :self.bg_dim] = x[..., :self.bg_dim] + x0_bigram * bigram_gates[0]
        post_skip_gate = None

        cache = {0: x}
        for i in range(L):
            is_paired = i in PAIRED_HEAD_LAYERS
            yarn_name = "yarn_paired_head" if is_paired else "yarn"
            mu = None
            if i == 4:
                post_gate = self.mudd_gate(x, 1, 41)
                xsa_alphas[4], xsa_alphas[7], attn_gates[10] = post_gate[..., 0:6], post_gate[..., 6:12], post_gate[..., 12:18]
                for layer, off in zip((4, 5, 7, 8, 9), range(18, 28, 2)):
                    x0_gates[layer], bigram_gates[layer] = post_gate[..., off:off + 1], post_gate[..., off + 1:off + 2]
                post_skip_gate = post_gate[..., 28:29]
                dc_weights[10] = (post_gate[..., 29:35], post_gate[..., 35:41])

            if i == 6:
                x = x + torch.sigmoid(skip_lambda) * post_skip_gate * cache[3]
            else:
                ai = i - (i > 6)
                qk_w, v_w, o_w = qk_per_layer[ai], v_per_layer[ai], o_per_layer[ai]
                attn_in = norm(cache.get(7, x))
                B = 1
                if i == L - 1:
                    cache[9] = x
                    mu = self.mudd(x, 0, 14)
                    v_mudd = (mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * x).view(B, T, H, hd)
                    x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[7]
                    ve_gate = torch.cat([mu[6], mu[7]], dim=-1).repeat_interleave(H // 2, dim=-1).unsqueeze(-1)
                    aux_v = (ve_gate * ve[i].view(B, T, H, hd) + v_mudd).view(B, T, -1)
                elif ve[i] is not None:
                    gate_in = torch.cat([attn_in[..., :6], ve[i][None, ..., :6]], dim=-1)
                    vg = 2 * torch.sigmoid(F.linear(gate_in, ve_gates[i].type_as(attn_in))).view(B, T, H, 1)
                    aux_v = (vg * ve[i].view(B, T, H, hd)).view(B, T, -1)
                else:
                    aux_v = None
                dc_w = dc_weights[i] if (i in DC_LAYERS and not is_paired) else None
                attn_out = self.attn(
                    i, attn_in, qk_w, v_w, o_w, sa_lambdas[i], bm_sizes[i], yarn_name,
                    key_offset[i], attn_gates[i] if i in ATTN_GATE_LAYERS else None,
                    aux_v, xsa_alphas[i], dc_w, doc,
                )
                if mu is not None:
                    x = mu[8] * x + mu[9] * attn_out + mu[10] * cache[0]
                    x[..., :self.bg_dim] = x[..., :self.bg_dim] + mu[11] * x0_bigram
                else:
                    x = resid_attn[i] * x + post_attn[i] * attn_out + x0 * x0_gates[i]
                    if i != 0:
                        x[..., :self.bg_dim] = x[..., :self.bg_dim] + x0_bigram * bigram_gates[i]

            normed = norm(x)
            m_out = self.mlp(normed, mlp_fcs[i], mlp_projs[i])
            if mu is not None:
                x = mu[12] * x + mu[13] * m_out
            else:
                x = resid_mlp[i] * x + post_mlp[i] * m_out
            if i in CACHE_LAYERS:
                cache[i] = x

        mu = self.mudd(x, 1, 5)
        ve_bank0 = ve[1][None].to(dtype=x.dtype)
        x = x + mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * cache[9] + mu[3] * ve_bank0 + mu[4] * cache[3]
        return norm(x)

    @torch.no_grad()
    def logits(self, ids, doc=None):
        x = self.hidden(ids, doc)[0]
        W = self.P["lm_head.weight"]
        if self.fp32_softcap:
            return chunked_logits(x, lambda h: 23 * torch.sigmoid(((h @ W.type_as(h)).float() + 5) / 7.5), chunk=2048)
        return chunked_logits(x, lambda h: 23 * torch.sigmoid((h @ W.type_as(h) + 5) / 7.5), chunk=2048)

    def loss(self, inputs, targets, doc=None):
        return F.cross_entropy(self.logits(inputs, doc), targets.long(), reduction="none")


def build(out, device):
    sd, meta = load_ckpt(out)
    dev = torch.device(device)
    P = {}
    for k, v in sd.items():
        dt = getattr(torch, meta["dtypes"].get(k, "float32"))
        P[k] = v.to(device=dev, dtype=dt)
    return Record90Ref(P, meta, dev, fp32_softcap=False)


def load(out, device):
    ref = build(out, device)

    def fn(ids):
        assert ids.shape[0] == 1
        return ref.logits(ids[0])[None]

    return Model(fn, CONTEXT, out, torch.device(device))


def _cpu_check_tiny(out, tok_path):
    """Build a small random record-#90 checkpoint for recipes/common/cpu_check.py."""
    from swe_pretrain_common import VOCAB, save_ckpt
    V, D, H, hd, qk_dim, L = VOCAB, 768, 6, 128, 96, 11
    bgV, bg_dim = 4096, 768
    bf = torch.bfloat16
    r = lambda *s, std=0.02, dt=bf: (torch.randn(*s) * std).to(dt)
    sd = {
        "lm_head.weight": r(D, V, std=0.05),
        "embed.weight": r(V, D, std=0.5),
        "value_embeds": r(5 * V, D, std=0.1),
        "ve_gate_bank": r(5, H, 12, std=0.3),
        "qk_bank": r(64, 2 * qk_dim, D, std=0.5 * D ** -0.5 * 3 ** 0.5),
        "vo_bank": r(24, H * hd, D, std=0.5 * D ** -0.5 * 3 ** 0.5),
        "mlp_bank": r(12, 2, 4 * D, D, std=0.5 * D ** -0.5),
        "smear_gate.weight": r(1, 12, std=0.3),
        "bigram_embed.weight": r(bgV, bg_dim, std=0.1),
        "bigram_sign_table": torch.randn(256, bg_dim).sign().to(bf),
        "post_lambdas": torch.ones(L, 2),
        "resid_lambdas": torch.full((L, 2), 1.1 ** 0.5),
        "scalars": torch.cat([torch.tensor([0.5, 1.0]).repeat(L), torch.tensor([0.3, -1.5, 1.0, 1.0])]),
        "mudd_w1": r(2, 64, D, std=0.05),
        "mudd_w2": r(2, 14, 64, std=0.3),
        "mudd_b2": r(2, 14, std=1.0),
        "_mudd_gate_scale": torch.tensor(0.1),
        "mudd_gate_w1": r(2, 64, D, std=0.05),
        "mudd_gate_w2": r(2, 41, 64, std=0.3),
        "mudd_gate_b2": r(2, 41, std=1.0),
    }
    rot_dim = qk_dim // 2
    af = ((1 / 1024) ** torch.linspace(0, 1, rot_dim // 2)).repeat_interleave(2)
    af = torch.cat([af, torch.zeros(qk_dim - rot_dim)])
    rot = 384 * af / (2 * math.pi)
    sf = 384 / CONTEXT_32K
    iw = torch.clamp((rot - 1) / 31, 0, 1)
    af = af * (sf + iw * (1 - sf))
    ascale = 0.1 * math.sqrt(hd / qk_dim) * (0.2 * math.log(CONTEXT_32K / 384) + 1)
    meta = dict(
        vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, qk_dim=qk_dim, model_dim=D,
        bigram_vocab_size=bgV, bigram_dim=bg_dim, bigram_sign_table_rows=256,
        ws_short=CONTEXT_32K, ws_long=CONTEXT_32K,
        yarn={
            "yarn": dict(angular_freq=af.tolist(), attn_scale=ascale, head_dim=qk_dim, paired=False),
            "yarn_paired_head": dict(angular_freq=af.tolist(), attn_scale=ascale, head_dim=qk_dim, paired=True),
        },
        dtypes={k: str(v.dtype).replace("torch.", "") for k, v in sd.items()},
    )
    save_ckpt(out, sd, meta, tok_path)
