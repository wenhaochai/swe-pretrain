"""SWE-PreTrain scoring interface for the speedrun #81 port (2026-04-22_MuddFormer).

Plain-PyTorch transcription of the record's eval forward (GPT.forward with self.training == False):
MUDD v3 connections on layers 9 and 10, paired-head QK Muon banks, single saved layer-7 activation
into layers 8-10 attention, no FlashAttention-3, no Triton, no FP8 custom ops, so it runs on CPU
and on any GPU. Context is locked to 32,768 tokens per RULE_32K.md.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import swe_pretrain_common as NC

CONTEXT = 32768
LOGIT_SLAB = 2048


def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


def next_multiple_of_n(v: float | int, *, n: int) -> int:
    return math.ceil(v / n) * n


def get_bigram_hash(x: Tensor, bigram_vocab_size: int) -> Tensor:
    """Exact transcription of train.py get_bigram_hash (int32 overflow arithmetic)."""
    mod = bigram_vocab_size - 1
    out = x.to(torch.int32).clone()
    out[0] = mod
    if out.numel() > 1:
        out[1:] = torch.bitwise_xor(36313 * out[1:], 27191 * out[:-1]) % mod
    return out


class CastedLinearT(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.zeros(in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.type_as(x)


class Yarn(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, paired: bool = False,
                 angular_freq: list[float] | None = None, attn_scale: float | None = None):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.paired = paired
        if angular_freq is not None:
            af = torch.tensor(angular_freq, dtype=torch.float32)
            self.register_buffer("angular_freq", af, persistent=False)
            self.attn_scale = float(attn_scale)
        else:
            af = (1 / 1024) ** torch.linspace(0, 1, steps=head_dim // 4, dtype=torch.float32)
            af = af.repeat_interleave(2)
            af = torch.cat([af, af.new_zeros(head_dim // 2)])
            rotations = 384 * af / (2 * torch.pi)
            scaling = 384 / 32768
            iw = torch.clamp((rotations - 1) / (32 - 1), 0, 1)
            af = af * (scaling + iw * (1 - scaling))
            self.register_buffer("angular_freq", af, persistent=False)
            self.attn_scale = 0.1 * (0.2 * math.log(32768 / 384) + 1)
        self._seq_cached = 0
        self.register_buffer("factor1", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("factor2", torch.empty(0, dtype=torch.bfloat16), persistent=False)

    def _ensure_tables(self, seq_len: int, device: torch.device):
        if seq_len <= self._seq_cached and self.factor1.device == device:
            return
        n = max(seq_len, self.max_seq_len)
        af = self.angular_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(n, dtype=torch.float32, device=device)
        if not self.paired:
            theta = torch.outer(t, af)
            f1 = theta.cos().to(torch.bfloat16)
            f2 = theta.sin().to(torch.bfloat16)
        else:
            theta1 = torch.outer(2 * t, af)
            theta2 = torch.outer(2 * t + 1, af)
            f1 = torch.cat((theta1.cos(), theta2.cos()), dim=-1).to(torch.bfloat16)
            f2 = torch.cat((theta1.sin(), theta2.sin()), dim=-1).to(torch.bfloat16)
        f2[..., 1::2] *= -1
        self.factor1 = f1
        self.factor2 = f2
        self._seq_cached = n

    def rotary(self, x_BTHD: Tensor) -> Tensor:
        T = x_BTHD.size(-3)
        self._ensure_tables(T, x_BTHD.device)
        f1 = self.factor1[None, :T, None, :]
        f2 = self.factor2[None, :T, None, :]
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return f1 * x_BTHD + f2 * x_flip


def _varlen_causal_sdpa(q: Tensor, k: Tensor, v: Tensor, doc_splits: list[int], window: int, scale: float) -> Tensor:
    """q, k, v: [1, S, H, D]. Right-padded per-segment causal SDPA (shape/strides/backend invariant to future splits)."""
    return NC.doc_causal_sdpa(q, k, v, doc_splits, window, scale)


def _relu_sq_mlp(x: Tensor, c_fc: Tensor, c_proj: Tensor) -> Tensor:
    post = F.relu(x @ c_fc.type_as(x).T).square()
    return post @ c_proj.type_as(x)


@dataclass(slots=True)
class AttnArgs:
    ve: Tensor | None
    sa_lambdas: Tensor
    doc_splits: list[int]
    bm_size: int
    yarn: Yarn
    key_offset: bool
    attn_gate_w: Tensor | None
    ve_gate_w: Tensor | None
    precomputed_ve_gate: Tensor | None = None


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, paired: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.paired = paired

    def forward(self, x: Tensor | tuple[Tensor, Tensor], attn_args: AttnArgs, qkvo_w: Tensor) -> Tensor:
        is_mudd = isinstance(x, tuple)
        if is_mudd:
            x, v_mudd = x
        B, T = x.size(0), x.size(1)
        yarn = attn_args.yarn
        ve, sa_lambdas, key_offset = attn_args.ve, attn_args.sa_lambdas, attn_args.key_offset
        doc_splits, bm_size = attn_args.doc_splits, attn_args.bm_size
        attn_gate_w, ve_gate_w = attn_args.attn_gate_w, attn_args.ve_gate_w

        q, k, v = F.linear(x, sa_lambdas[0] * qkvo_w[:self.dim * 3].type_as(x)).view(
            B, T, 3 * self.num_heads, self.head_dim
        ).chunk(3, dim=-2)
        if is_mudd:
            v = v + v_mudd
        q, k = norm(q), norm(k)

        if not self.paired:
            q, k = yarn.rotary(q), yarn.rotary(k)
            if key_offset and T > 1:
                k = k.clone()
                k[:, 1:, :, self.head_dim // 2:] = k[:, :-1, :, self.head_dim // 2:].clone()
            if ve is not None:
                if attn_args.precomputed_ve_gate is not None:
                    ve_gate_out = attn_args.precomputed_ve_gate + 2.0
                else:
                    ve_gate_out = 2 * torch.sigmoid(
                        F.linear(torch.cat([x[..., :6], ve[None, ..., :6]], dim=-1), ve_gate_w)
                    ).view(B, T, self.num_heads, 1)
                v = v + ve_gate_out * ve.view_as(v)
            splits = doc_splits
            win = bm_size
        else:
            q = q.view(B, T, self.num_heads // 2, self.head_dim * 2)
            k = k.view(B, T, self.num_heads // 2, self.head_dim * 2)
            v = v.reshape(B, T * 2, self.num_heads // 2, self.head_dim)
            q, k = yarn.rotary(q), yarn.rotary(k)
            q = q.view(B, T * 2, self.num_heads // 2, self.head_dim)
            k = k.view(B, T * 2, self.num_heads // 2, self.head_dim)
            if ve is not None:
                ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T * 2, self.num_heads // 2, 1)
                v = v + ve_gate_out * ve.view_as(v)
            splits = [2 * s for s in doc_splits]
            win = 2 * bm_size

        y = _varlen_causal_sdpa(q, k, v, splits, win, yarn.attn_scale)
        y = y.reshape(B, T, self.num_heads, self.head_dim)
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w)).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, sa_lambdas[1] * qkvo_w[self.dim * 3:].type_as(y))
        return y


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, head_dim: int, model_dim: int,
                 bigram_vocab_size: int, ws_short: int = 32768, ws_long: int = 32768,
                 yarn_cfg: dict | None = None, yarn_paired_cfg: dict | None = None,
                 num_qk_padded: int = 64, num_vo_padded: int = 24, pad_size: int = 0):
        super().__init__()
        self.num_layers = num_layers
        self.vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.bigram_vocab_size = bigram_vocab_size
        self.ws_short = ws_short
        self.ws_long = ws_long

        self.smear_gate = nn.Linear(12, 1, bias=False, dtype=torch.bfloat16)
        self.skip_gate = nn.Linear(12, 1, bias=False, dtype=torch.bfloat16)
        self.value_embeds = nn.Parameter(torch.zeros(5 * self.vocab_size, model_dim, dtype=torch.bfloat16))
        self.attn_gate_bank = nn.Parameter(torch.zeros(num_layers - 1, num_heads, 12, dtype=torch.bfloat16))
        self.ve_gate_bank = nn.Parameter(torch.zeros(5, num_heads, 12, dtype=torch.bfloat16))
        self.gate_filler_nones = [None] * (num_layers - 6)

        num_attn_layers = num_layers - 1
        hdim = num_heads * head_dim
        mlp_hdim = 4 * model_dim
        self._num_attn_layers = num_attn_layers
        self._num_qk_groups = num_attn_layers * 2 * (num_heads // 2)

        self.qk_bank = nn.Parameter(torch.zeros(num_qk_padded, head_dim * 2, model_dim, dtype=torch.bfloat16))
        self.vo_bank = nn.Parameter(torch.zeros(num_vo_padded, hdim, hdim, dtype=torch.bfloat16))
        self.mlp_bank = nn.Parameter(torch.zeros(12, 2, mlp_hdim, model_dim, dtype=torch.bfloat16))

        self.paired_head_layers = [0, 2, 5, 9]
        self.attn = CausalSelfAttention(model_dim, head_dim, num_heads, paired=False)
        self.attn_paired = CausalSelfAttention(model_dim, head_dim, num_heads, paired=True)
        self.yarn = Yarn(head_dim, CONTEXT, paired=False,
                         angular_freq=yarn_cfg["angular_freq"] if yarn_cfg else None,
                         attn_scale=yarn_cfg["attn_scale"] if yarn_cfg else None)
        self.yarn_paired_head = Yarn(head_dim, CONTEXT, paired=True,
                                     angular_freq=yarn_paired_cfg["angular_freq"] if yarn_paired_cfg else None,
                                     attn_scale=yarn_paired_cfg["attn_scale"] if yarn_paired_cfg else None)

        self.lm_head = CastedLinearT(model_dim, self.vocab_size)
        self.embed = nn.Embedding(self.vocab_size, model_dim, dtype=torch.bfloat16)
        self.bigram_embed = nn.Embedding(bigram_vocab_size, model_dim, dtype=torch.bfloat16)

        self.post_lambdas = nn.Parameter(torch.ones(num_layers, 2, dtype=torch.float32))
        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))
        self.bigram_lambdas = nn.Parameter(0.05 * torch.ones(num_layers, dtype=torch.float32))
        self.resid_lambdas = nn.Parameter(torch.full((num_layers, 2), 1.1 ** 0.5, dtype=torch.float32))
        self.scalars = nn.Parameter(torch.zeros(2 * num_layers + 2 + pad_size, dtype=torch.float32))

        self._mudd_C = 2
        self._mudd_L = 3
        self._mudd_L10 = 5
        self._mudd_L_with_gate = self._mudd_L + 5
        self._mudd_scale = 0.2 / math.sqrt(self._mudd_L)
        self._mudd_gate_repeat = num_heads // self._mudd_C
        inter_dim = 64
        self.dense_w1 = nn.Parameter(torch.zeros(2, inter_dim, model_dim, dtype=torch.bfloat16))
        self.dense_w2 = nn.Parameter(torch.zeros(2, inter_dim, self._mudd_C, self._mudd_L_with_gate, dtype=torch.bfloat16))
        self.dense_bs = nn.Parameter(torch.zeros(2, self._mudd_C, self._mudd_L_with_gate, dtype=torch.bfloat16))

    @torch.no_grad()
    def logits_1d(self, input_seq: Tensor) -> Tensor:
        T = input_seq.numel()
        doc_splits = NC.pack_chunk_doc_splits(input_seq)  # SWE-PreTrain: causal BOS / post-EOS document segmentation

        ws_short, ws_long = self.ws_short, self.ws_long
        bm_sizes = [ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        key_offset = [i in (3, 10) for i in range(self.num_layers)]

        sa_lambdas = self.scalars[:2 * self.num_layers].view(-1, 2)
        smear_lambda = self.scalars[2 * self.num_layers]
        skip_lambda = self.scalars[2 * self.num_layers + 1]
        resid_lambdas_attn = self.resid_lambdas[:, 0].bfloat16().unbind(0)
        resid_lambdas_mlp = self.resid_lambdas[:, 1].bfloat16().unbind(0)
        post_lambdas_attn = self.post_lambdas[:, 0].bfloat16().unbind(0)
        post_lambdas_mlp = self.post_lambdas[:, 1].bfloat16().unbind(0)
        x0_lambdas = self.x0_lambdas.bfloat16().unbind(0)
        bigram_lambdas = self.bigram_lambdas.bfloat16().unbind(0)
        ag = self.attn_gate_bank.unbind(0)
        veg = self.ve_gate_bank.unbind(0)
        attn_gates = [*ag[:6], None, *ag[6:]]
        ve_gates = [None, veg[0], veg[1], *self.gate_filler_nones, veg[2], veg[3], veg[4]]

        qk_all = self.qk_bank[:self._num_qk_groups].view(self._num_attn_layers, -1, self.qk_bank.shape[-1])
        vo_flat = self.vo_bank[:self._num_attn_layers * 2].view(self._num_attn_layers, 2, *self.vo_bank.shape[1:]).flatten(1, 2)
        attn_weights = torch.cat([qk_all, vo_flat], dim=1).unbind(0)
        mlp_all = self.mlp_bank.flatten(0, 1).unbind(0)
        mlp_fcs = mlp_all[0::2]
        mlp_projs = mlp_all[1::2]

        bigram_input_seq = get_bigram_hash(input_seq, self.bigram_vocab_size)
        x = self.embed(input_seq)
        x0_bigram = self.bigram_embed(bigram_input_seq)[None]

        ve_raw = self.value_embeds.view(5, self.vocab_size, -1)[:, input_seq]
        ve = [None, ve_raw[0], ve_raw[1], *self.gate_filler_nones, ve_raw[2], ve_raw[3], ve_raw[4]]

        if T > 1:
            smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
            x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        x = x + x0_bigram * bigram_lambdas[0]
        x0_inject = (x0 * x0_lambdas[0],) + tuple(x0 * x0_lambdas[i] + x0_bigram * bigram_lambdas[i] for i in range(1, self.num_layers))
        skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(self.skip_gate(x0[..., :self.skip_gate.weight.size(-1)]))

        h7_snap = None
        h9_snap = None
        v_mudd = None
        next_ve_gate = None
        next_resid_attn_gate = None
        next_post_attn_gate = None
        next_resid_mlp_gate = None
        next_post_mlp_gate = None
        next_x0_lambda_gate = None
        next_bigram_lambda_gate = None

        x0 = x.clone()
        skip_connection = None
        for i in range(self.num_layers):
            yarn = self.yarn_paired_head if i in self.paired_head_layers else self.yarn
            attn_args = AttnArgs(
                ve=ve[i], sa_lambdas=sa_lambdas[i], doc_splits=doc_splits, bm_size=bm_sizes[i],
                yarn=yarn, key_offset=key_offset[i], attn_gate_w=attn_gates[i], ve_gate_w=ve_gates[i],
                precomputed_ve_gate=next_ve_gate,
            )
            next_ve_gate = None
            attn_idx = i - (i > 6) if i != 6 else None
            qkvo_w = attn_weights[attn_idx] if attn_idx is not None else None
            c_fc = mlp_fcs[i]
            c_proj = mlp_projs[i]
            attn = self.attn_paired if i in self.paired_head_layers else self.attn

            if i == 6:
                x = x + skip_gate_out * skip_connection
            else:
                attn_in = h7_snap if h7_snap is not None else x
                if v_mudd is not None:
                    attn_out = attn((norm(attn_in), v_mudd), attn_args, qkvo_w)
                    v_mudd = None
                else:
                    attn_out = attn(norm(attn_in), attn_args, qkvo_w)
                if next_resid_attn_gate is not None:
                    x0_inj = next_x0_lambda_gate * x0 + next_bigram_lambda_gate * x0_bigram
                    x = next_resid_attn_gate * x + next_post_attn_gate * attn_out + x0_inj
                    next_resid_attn_gate = None
                    next_post_attn_gate = None
                    next_x0_lambda_gate = None
                    next_bigram_lambda_gate = None
                else:
                    x = resid_lambdas_attn[i] * x + post_lambdas_attn[i] * attn_out + x0_inject[i]

            if next_resid_mlp_gate is not None:
                x = next_resid_mlp_gate * x + next_post_mlp_gate * _relu_sq_mlp(norm(x), c_fc, c_proj)
                next_resid_mlp_gate = None
                next_post_mlp_gate = None
            else:
                x = resid_lambdas_mlp[i] * x + post_lambdas_mlp[i] * _relu_sq_mlp(norm(x), c_fc, c_proj)

            if i == self.num_layers - 2:
                dw1 = F.gelu(F.linear(x, self.dense_w1[0]))
                dw = torch.einsum("BTd, dCL -> BTCL", dw1, self.dense_w2[0])
                dw = (dw + self.dense_bs[0]) * self._mudd_scale
                m_v0, m_v7, m_v9 = dw[..., 0, :self._mudd_L].split(1, dim=-1)
                v_mudd_raw = 1.15 * (m_v0 * x0 + m_v7 * h7_snap + m_v9 * x)
                v_mudd = v_mudd_raw.view(v_mudd_raw.size(0), v_mudd_raw.size(1), self.attn.num_heads, self.attn.head_dim)
                m_r0, m_r7, m_r9 = dw[..., 1, :self._mudd_L].split(1, dim=-1)
                h9_snap = x
                x = (1 + m_r9) * x + m_r0 * x0 + m_r7 * h7_snap
                ve_gate_extra = dw[..., self._mudd_L]
                next_ve_gate = ve_gate_extra.repeat_interleave(self._mudd_gate_repeat, dim=-1).unsqueeze(-1)
                next_resid_attn_gate = dw[..., 0, self._mudd_L + 1].unsqueeze(-1)
                next_post_attn_gate = dw[..., 0, self._mudd_L + 2].unsqueeze(-1)
                next_resid_mlp_gate = dw[..., 1, self._mudd_L + 1].unsqueeze(-1)
                next_post_mlp_gate = dw[..., 1, self._mudd_L + 2].unsqueeze(-1)
                next_x0_lambda_gate = dw[..., 0, self._mudd_L + 3].unsqueeze(-1)
                next_bigram_lambda_gate = dw[..., 0, self._mudd_L + 4].unsqueeze(-1)

            if i == 3:
                skip_connection = x
            if i == 7:
                h7_snap = x

        dw1 = F.gelu(F.linear(x, self.dense_w1[1]))
        dw_r = torch.einsum("BTd, dL -> BTL", dw1, self.dense_w2[1, :, 1, :self._mudd_L10])
        dw_r = (dw_r + self.dense_bs[1, 1, :self._mudd_L10]) * self._mudd_scale
        m_r0, m_r7, m_r9, m_rve, m_rsk = dw_r.split(1, dim=-1)
        ve_bank0 = ve[1][None].to(dtype=x.dtype)
        x = x + m_r0 * x0 + m_r7 * h7_snap + m_r9 * h9_snap + m_rve * ve_bank0 + m_rsk * skip_connection

        x = norm(x)[0]
        w = self.lm_head.weight.type_as(x)
        return NC.chunked_logits(x, lambda h: 23 * torch.sigmoid((h @ w + 5) / 7.5))


def load(ckpt_dir: str, device) -> NC.Model:
    dev = torch.device(device)
    sd, meta = NC.load_ckpt(ckpt_dir)
    L = meta["num_layers"]
    pad_size = sd["scalars"].numel() - (2 * L + 2)
    model = GPT(
        vocab_size=meta["vocab_size"], num_layers=L, num_heads=meta["num_heads"],
        head_dim=meta["head_dim"], model_dim=meta["model_dim"],
        bigram_vocab_size=meta["bigram_vocab_size"],
        ws_short=meta.get("ws_short", CONTEXT), ws_long=meta.get("ws_long", CONTEXT),
        yarn_cfg=meta.get("yarn"), yarn_paired_cfg=meta.get("yarn_paired_head"),
        num_qk_padded=sd["qk_bank"].shape[0], num_vo_padded=sd["vo_bank"].shape[0],
        pad_size=pad_size,
    ).to(dev)
    dtypes = meta.get("dtypes", {})
    with torch.no_grad():
        for name, param in model.named_parameters():
            dt = getattr(torch, dtypes.get(name, "bfloat16" if param.dtype == torch.bfloat16 else "float32"))
            param.data = sd[name].to(device=dev, dtype=dt)
    model.eval()

    def logits_fn(ids: Tensor) -> Tensor:
        if ids.shape[0] == 1:
            return model.logits_1d(ids[0])[None]
        return torch.stack([model.logits_1d(seq) for seq in ids], dim=0)

    return NC.Model(logits_fn, CONTEXT, ckpt_dir, dev, module=model)


def _cpu_check_tiny(out: str, tok: str):
    torch.manual_seed(0)
    V, L, H, hd, D, bgV = NC.VOCAB, 11, 6, 16, 96, 4096
    m = GPT(vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, model_dim=D, bigram_vocab_size=bgV)
    for name, p in m.named_parameters():
        if p.dtype == torch.float32:
            nn.init.normal_(p, mean=0.5, std=0.1)
        else:
            p.data = (torch.randn_like(p, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    sd = m.state_dict()
    meta = dict(
        vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, model_dim=D, bigram_vocab_size=bgV,
        ws_short=CONTEXT, ws_long=CONTEXT,
        yarn=dict(angular_freq=m.yarn.angular_freq.tolist(), attn_scale=m.yarn.attn_scale),
        yarn_paired_head=dict(angular_freq=m.yarn_paired_head.angular_freq.tolist(),
                              attn_scale=m.yarn_paired_head.attn_scale),
        dtypes={k: str(v.dtype).replace("torch.", "") for k, v in sd.items()},
    )
    NC.save_ckpt(out, sd, meta, tok)
