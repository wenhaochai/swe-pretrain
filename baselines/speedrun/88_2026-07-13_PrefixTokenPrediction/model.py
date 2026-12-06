"""SWE-PreTrain scoring interface for speedrun #88 (2026-07-13_PrefixTokenPrediction, 32K context lock).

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
XSA_LAYERS = frozenset((1, 3, 4, 7, 8, 10))
KEY_OFFSET_LAYERS = frozenset((3, 10))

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


def _rotary(x_BTHD, f1, f2):
    T = x_BTHD.size(-3)
    f1_v = f1[None, :T, None, :]
    f2_v = f2[None, :T, None, :]
    x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).reshape(x_BTHD.shape)
    return f1_v * x_BTHD + f2_v * x_flip


def _attention(q, k, v, window, scale, doc):
    T = q.shape[0]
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


class Record88Ref:
    def __init__(self, sd, meta, device):
        self.d = device
        self.P = sd
        self.meta = meta
        self.V = meta["vocab_size"]
        self.L = meta["num_layers"]
        self.H = meta["num_heads"]
        self.hd = meta["head_dim"]
        self.dim = meta["model_dim"]
        self.bgV = meta["bigram_vocab_size"]
        self.bg_dim = meta["bigram_dim"]
        self.ws_short = meta["ws_short"]
        self.ws_long = meta["ws_long"]
        self.yarn = meta["yarn"]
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

    def attn(self, i, x, qkvo_w, sa, window, yarn_name, key_offset, attn_gate_w, aux_v, xsa_alpha, doc):
        B, T = x.size(0), x.size(1)
        H, hd, dim = self.H, self.hd, self.dim
        paired = i in PAIRED_HEAD_LAYERS
        f1, f2 = self.factors(yarn_name, T)
        scale = self.yarn[yarn_name]["attn_scale"]
        q, k, v = F.linear(x, sa[0] * qkvo_w[:dim * 3].type_as(x)).view(B, T, 3 * H, hd).chunk(3, dim=-2)
        q, k = norm(q), norm(k)
        if not paired:
            q, k = _rotary(q, f1, f2), _rotary(k, f1, f2)
            if key_offset:
                k = k.clone()
                k[:, 1:, :, hd // 2:] = k[:, :-1, :, hd // 2:].clone()
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            y = _attention(q[0], k[0], v[0], window, scale, doc).view(B, T, H, hd)
        else:
            q = q.view(B, T, H // 2, hd * 2)
            k = k.view(B, T, H // 2, hd * 2)
            v = v.reshape(B, T * 2, H // 2, hd)
            q, k = _rotary(q, f1, f2), _rotary(k, f1, f2)
            q = q.reshape(B, T * 2, H // 2, hd)
            k = k.reshape(B, T * 2, H // 2, hd)
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            doc2 = doc.repeat_interleave(2) if doc is not None else None
            y = _attention(q[0], k[0], v[0], 2 * window, scale, doc2).reshape(B, T, H, hd)
        if xsa_alpha is not None and not paired:
            vn = F.normalize(v, dim=-1, eps=1e-4)
            proj = (y * vn).sum(-1, keepdim=True)
            alpha = torch.tanh(xsa_alpha).type_as(y).view(1, 1, H, 1)
            y = y - alpha * proj * vn
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w.type_as(x))).view(B, T, H, 1)
        y = y.contiguous().view(B, T, H * hd)
        return F.linear(y, sa[1] * qkvo_w[dim * 3:].type_as(y))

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
        x0_lambdas = P["x0_lambdas"].bfloat16().unbind(0)
        bigram_lambdas = P["bigram_lambdas"].bfloat16().unbind(0)

        ag = P["attn_gate_bank"].unbind(0)
        veg = P["ve_gate_bank"].unbind(0)
        attn_gates = [*ag[:6], None, *ag[6:]]
        ve_gates = [None, veg[0], veg[1]] + [None] * (L - 6) + [veg[2], veg[3], veg[4]]
        xsa_raw = P["xsa_alphas"].unbind(0)
        xsa_alphas = [xsa_raw[j] if j in XSA_LAYERS else None for j in range(L)]

        qk_all = P["qk_bank"][:num_qk_groups].view(num_attn_layers, -1, P["qk_bank"].shape[-1])
        vo_flat = P["vo_bank"][:num_attn_layers * 2].view(num_attn_layers, 2, *P["vo_bank"].shape[1:]).flatten(1, 2)
        attn_weights = torch.cat([qk_all, vo_flat], dim=1).unbind(0)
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

        # In-place pre-layer-0 bigram injection (mutates shared x / x0 tensor, matching train.py lines 1431-1434)
        x[..., :self.bg_dim] = x[..., :self.bg_dim] + x0_bigram * bigram_lambdas[0]
        x0_inject = tuple(x0 * x0_lambdas[i] for i in range(L))
        bg_inject = (None,) + tuple(x0_bigram * bigram_lambdas[i] for i in range(1, L))
        skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(
            F.linear(x0[..., :12], P["skip_gate.weight"].type_as(x0))
        )

        cache = {0: x}
        for i in range(L):
            is_paired = i in PAIRED_HEAD_LAYERS
            yarn_name = "yarn_paired_head" if is_paired else "yarn"
            mu = None
            if i == 6:
                x = x + skip_gate_out * cache[3]
            else:
                qkvo_w = attn_weights[i - (i > 6)]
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
                attn_out = self.attn(
                    i, attn_in, qkvo_w, sa_lambdas[i], bm_sizes[i], yarn_name,
                    key_offset[i], attn_gates[i], aux_v, xsa_alphas[i], doc,
                )
                if mu is not None:
                    x = mu[8] * x + mu[9] * attn_out + mu[10] * cache[0]
                    x[..., :self.bg_dim] = x[..., :self.bg_dim] + mu[11] * x0_bigram
                else:
                    x = resid_attn[i] * x + post_attn[i] * attn_out + x0_inject[i]
                    if bg_inject[i] is not None:
                        x[..., :self.bg_dim] = x[..., :self.bg_dim] + bg_inject[i]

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
    return Record88Ref(P, meta, dev)


def load(out, device):
    ref = build(out, device)

    def fn(ids):
        assert ids.shape[0] == 1
        return ref.logits(ids[0])[None]

    return Model(fn, CONTEXT, out, torch.device(device))


def _cpu_check_tiny(out, tok_path):
    """Build a small random record-#88 checkpoint for recipes/common/cpu_check.py."""
    from swe_pretrain_common import VOCAB, save_ckpt
    V, D, H, hd, L = VOCAB, 768, 6, 128, 11
    bgV, bg_dim = 4096, 192
    bf = torch.bfloat16
    r = lambda *s, std=0.02, dt=bf: (torch.randn(*s) * std).to(dt)
    sd = {
        "lm_head.weight": r(D, V, std=0.05),
        "embed.weight": r(V, D, std=0.5),
        "value_embeds": r(5 * V, D, std=0.1),
        "attn_gate_bank": r(10, H, 12, std=0.3),
        "ve_gate_bank": r(5, H, 12, std=0.3),
        "qk_bank": r(64, 2 * hd, D, std=0.5 * D ** -0.5 * 3 ** 0.5),
        "vo_bank": r(24, H * hd, H * hd, std=0.5 * D ** -0.5 * 3 ** 0.5),
        "mlp_bank": r(12, 2, 4 * D, D, std=0.5 * D ** -0.5),
        "smear_gate.weight": r(1, 12, std=0.3),
        "skip_gate.weight": r(1, 12, std=0.3),
        "bigram_embed.weight": r(bgV, bg_dim, std=0.1),
        "bigram_sign_table": torch.randn(256, bg_dim).sign().to(bf),
        "post_lambdas": torch.ones(L, 2),
        "x0_lambdas": torch.full((L,), 0.05),
        "bigram_lambdas": torch.full((L,), 0.05),
        "resid_lambdas": torch.full((L, 2), 1.1 ** 0.5),
        "xsa_alphas": torch.full((L, H), 0.1),
        "scalars": torch.cat([torch.tensor([0.5, 1.0]).repeat(L), torch.tensor([0.3, -1.5, 1.0, 1.0])]),
        "mudd_w1": r(2, 64, D, std=0.05),
        "mudd_w2": r(2, 14, 64, std=0.3),
        "mudd_b2": r(2, 14, std=1.0),
    }
    af = ((1 / 1024) ** torch.linspace(0, 1, hd // 4)).repeat_interleave(2)
    af = torch.cat([af, torch.zeros(hd // 2)])
    rot = 384 * af / (2 * math.pi)
    sf = 384 / CONTEXT_32K
    iw = torch.clamp((rot - 1) / 31, 0, 1)
    af = af * (sf + iw * (1 - sf))
    ascale = 0.1 * (0.2 * math.log(CONTEXT_32K / 384) + 1)
    meta = dict(
        vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, model_dim=D,
        bigram_vocab_size=bgV, bigram_dim=bg_dim, bigram_sign_table_rows=256,
        ws_short=CONTEXT_32K, ws_long=CONTEXT_32K,
        yarn={
            "yarn": dict(angular_freq=af.tolist(), attn_scale=ascale, head_dim=hd, paired=False),
            "yarn_paired_head": dict(angular_freq=af.tolist(), attn_scale=ascale, head_dim=hd, paired=True),
        },
        dtypes={k: str(v.dtype).replace("torch.", "") for k, v in sd.items()},
    )
    save_ckpt(out, sd, meta, tok_path)
