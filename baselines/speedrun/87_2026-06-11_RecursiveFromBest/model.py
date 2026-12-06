"""SWE-PreTrain scoring interface for the speedrun #87 port (2026-06-11_RecursiveFromBest).

Plain-PyTorch transcription of the record's eval forward (GPT.forward with self.training == False):
paired-head attention on layers [0, 5], learnable XSA on layers {1, 3, 4, 7, 8, 10}, MUDD skip
connections at layer 10 and post-loop, and sign-trick bigram embeddings, with no FlashAttention-3,
no Triton kernels, and no FP8 custom ops, so it runs on CPU and on any GPU.
Context is locked to 32,768 tokens per RULE_32K.md.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import swe_pretrain_common as NC

CONTEXT = 32768


def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


def next_multiple_of_n(v: float | int, *, n: int) -> int:
    return math.ceil(v / n) * n


def compute_bigram_hash(x: Tensor, bigram_vocab_size: int) -> Tensor:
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


@dataclass
class AttnArgs:
    sa_lambdas: Tensor
    doc_splits: list[int]
    bm_size: int
    yarn: Yarn
    key_offset: bool
    attn_gate_w: Tensor
    aux_v: Tensor | None
    xsa_alpha: Tensor | None


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, paired: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.paired = paired

    def forward(self, x: Tensor, attn_args: AttnArgs, qkvo_w: Tensor) -> Tensor:
        B, T = x.size(0), x.size(1)
        aux_v, attn_gate_w = attn_args.aux_v, attn_args.attn_gate_w
        sa_lambdas, key_offset = attn_args.sa_lambdas, attn_args.key_offset
        doc_splits, bm_size = attn_args.doc_splits, attn_args.bm_size
        yarn = attn_args.yarn

        q, k, v = F.linear(x, sa_lambdas[0] * qkvo_w[:self.dim * 3].type_as(x)).view(
            B, T, 3 * self.num_heads, self.head_dim
        ).chunk(3, dim=-2)
        q, k = norm(q), norm(k)

        if not self.paired:
            q, k = yarn.rotary(q), yarn.rotary(k)
            if key_offset and T > 1:
                k = k.clone()
                k[:, 1:, :, self.head_dim // 2:] = k[:, :-1, :, self.head_dim // 2:].clone()
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            splits = doc_splits
            win = bm_size
        else:
            q = q.view(B, T, self.num_heads // 2, self.head_dim * 2)
            k = k.view(B, T, self.num_heads // 2, self.head_dim * 2)
            v = v.reshape(B, T * 2, self.num_heads // 2, self.head_dim)
            q, k = yarn.rotary(q), yarn.rotary(k)
            q = q.view(B, T * 2, self.num_heads // 2, self.head_dim)
            k = k.view(B, T * 2, self.num_heads // 2, self.head_dim)
            if aux_v is not None:
                v = v + aux_v.view_as(v)
            splits = [2 * s for s in doc_splits]
            win = 2 * bm_size

        y = _varlen_causal_sdpa(q, k, v, splits, win, yarn.attn_scale)
        y = y.reshape(B, T, self.num_heads, self.head_dim)
        if attn_args.xsa_alpha is not None and not self.paired:
            vn = F.normalize(v, dim=-1, eps=1e-4)
            proj = (y * vn).sum(-1, keepdim=True)
            alpha = torch.tanh(attn_args.xsa_alpha).type_as(y).view(1, 1, self.num_heads, 1)
            y = y - alpha * proj * vn
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w.type_as(x))).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, sa_lambdas[1] * qkvo_w[self.dim * 3:].type_as(y))
        return y


def _relu_sq_mlp(x: Tensor, c_fc: Tensor, c_proj: Tensor) -> Tensor:
    post = F.relu(x @ c_fc.type_as(x).T).square()
    return post @ c_proj.type_as(x)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, head_dim: int, model_dim: int,
                 bigram_vocab_size: int, bigram_dim: int = 192, bigram_sign_table_rows: int = 8192,
                 ws_short: int = 32768, ws_long: int = 32768,
                 yarn_cfg: dict | None = None, yarn_paired_cfg: dict | None = None, pad_size: int = 0,
                 mudd_dim: int = 64, world_size: int = 8):
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.model_dim = model_dim
        self.vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.bigram_vocab_size = bigram_vocab_size
        self.bigram_dim = bigram_dim
        self.ws_short = ws_short
        self.ws_long = ws_long

        self.lm_head = CastedLinearT(model_dim, self.vocab_size)
        self.embed = nn.Embedding(self.vocab_size, model_dim, dtype=torch.bfloat16)

        self.cache_layers = [3, 7]
        self.paired_head_layers = [0, 5]
        self.xsa_layers = {1, 3, 4, 7, 8, 10}

        self.attn = CausalSelfAttention(model_dim, head_dim, num_heads, paired=False)
        self.attn_paired = CausalSelfAttention(model_dim, head_dim, num_heads, paired=True)
        self.yarn = Yarn(head_dim, CONTEXT, paired=False,
                         angular_freq=yarn_cfg["angular_freq"] if yarn_cfg else None,
                         attn_scale=yarn_cfg["attn_scale"] if yarn_cfg else None)
        self.yarn_paired_head = Yarn(head_dim, CONTEXT, paired=True,
                                     angular_freq=yarn_paired_cfg["angular_freq"] if yarn_paired_cfg else None,
                                     attn_scale=yarn_paired_cfg["attn_scale"] if yarn_paired_cfg else None)

        self.value_embeds = nn.Parameter(torch.zeros(5 * self.vocab_size, model_dim, dtype=torch.bfloat16))
        self.attn_gate_bank = nn.Parameter(torch.zeros(num_layers - 1, num_heads, 12, dtype=torch.bfloat16))
        self.ve_gate_bank = nn.Parameter(torch.zeros(5, num_heads, 12, dtype=torch.bfloat16))
        self.gate_filler_nones = [None] * (num_layers - 6)

        num_attn_layers = num_layers - 1
        hdim = num_heads * head_dim
        mlp_hdim = 4 * model_dim
        self._num_attn_layers = num_attn_layers
        num_qk_groups = num_attn_layers * 2 * (num_heads // 2)
        self._num_qk_groups = num_qk_groups
        num_qk_padded = next_multiple_of_n(num_qk_groups, n=world_size)
        self.qk_bank = nn.Parameter(torch.zeros(num_qk_padded, head_dim * 2, model_dim, dtype=torch.bfloat16))

        num_vo_real = num_attn_layers * 2
        num_vo_padded = next_multiple_of_n(num_vo_real, n=world_size)
        self.vo_bank = nn.Parameter(torch.zeros(num_vo_padded, hdim, hdim, dtype=torch.bfloat16))
        self.mlp_bank = nn.Parameter(torch.zeros(num_layers + 1, 2, mlp_hdim, model_dim, dtype=torch.bfloat16))

        self.smear_gate = nn.Linear(12, 1, bias=False, dtype=torch.bfloat16)
        self.skip_gate = nn.Linear(12, 1, bias=False, dtype=torch.bfloat16)
        self.bigram_embed = nn.Embedding(bigram_vocab_size, bigram_dim, dtype=torch.bfloat16)
        self.register_buffer("bigram_sign_table", torch.ones(bigram_sign_table_rows, bigram_dim, dtype=torch.bfloat16))

        self.post_lambdas = nn.Parameter(torch.ones(num_layers, 2, dtype=torch.float32))
        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))
        self.bigram_lambdas = nn.Parameter(0.05 * torch.ones(num_layers, dtype=torch.float32))
        self.resid_lambdas = nn.Parameter(torch.full((num_layers, 2), 1.1 ** 0.5, dtype=torch.float32))
        self.xsa_alphas = nn.Parameter(torch.zeros(num_layers, num_heads, dtype=torch.float32))
        self.scalars = nn.Parameter(torch.zeros(2 * num_layers + 2 + pad_size, dtype=torch.float32))

        self._mudd_scale = 0.1
        self.mudd_w1 = nn.Parameter(torch.zeros(2, mudd_dim, model_dim, dtype=torch.bfloat16))
        self.mudd_w2 = nn.Parameter(torch.zeros(2, 14, mudd_dim, dtype=torch.bfloat16))
        self.mudd_b2 = nn.Parameter(torch.zeros(2, 14, dtype=torch.bfloat16))

    def forward_mudd(self, x: Tensor, idx: int, num_coef: int):
        h = F.gelu(F.linear(x, self.mudd_w1[idx]))
        out = (F.linear(h, self.mudd_w2[idx, :num_coef]) + self.mudd_b2[idx, :num_coef]) * self._mudd_scale
        return out.split(1, dim=-1)

    @torch.no_grad()
    def logits_1d(self, input_seq: Tensor, doc_splits: list[int] | None = None) -> Tensor:
        T = input_seq.numel()
        if doc_splits is None:
            doc_splits = NC.pack_chunk_doc_splits(input_seq)  # SWE-PreTrain: causal BOS / post-EOS document segmentation

        ws_short, ws_long = self.ws_short, self.ws_long
        bm_sizes = [ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        key_offset = [i in (3, 10) for i in range(self.num_layers)]

        sa_lambdas = self.scalars[: 2 * self.num_layers].view(-1, 2)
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
        xsa_alpha_per_layer = self.xsa_alphas.unbind(0)
        xsa_alphas = [xsa_alpha_per_layer[j] if j in self.xsa_layers else None for j in range(self.num_layers)]

        qk_all = self.qk_bank[:self._num_qk_groups].view(self._num_attn_layers, -1, self.qk_bank.shape[-1])
        vo_flat = self.vo_bank[:self._num_attn_layers * 2].view(self._num_attn_layers, 2, *self.vo_bank.shape[1:]).flatten(1, 2)
        attn_weights = torch.cat([qk_all, vo_flat], dim=1).unbind(0)
        mlp_all = self.mlp_bank.flatten(0, 1).unbind(0)
        mlp_fcs = mlp_all[0::2]
        mlp_projs = mlp_all[1::2]

        x = self.embed(input_seq)
        seq_i32 = input_seq.to(torch.int32)
        bigram_seq = compute_bigram_hash(seq_i32, self.bigram_vocab_size)
        sign_idx = torch.zeros_like(seq_i32)
        if T > 1:
            sign_idx[1:] = (seq_i32[:-1] ^ seq_i32[1:]) % self.bigram_sign_table.shape[0]
        bigram_signs = self.bigram_sign_table[sign_idx.long()]
        x0_bigram = (self.bigram_embed(bigram_seq) * bigram_signs)[None]

        ve_raw = self.value_embeds.view(5, self.vocab_size, -1)[:, input_seq]
        ve = [None, ve_raw[0], ve_raw[1], *self.gate_filler_nones, ve_raw[2], ve_raw[3], ve_raw[4]]

        if T > 1:
            smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
            x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        # In-place pre-layer-0 bigram injection (mutates shared x / x0 tensor, matching train.py)
        x[..., :self.bigram_dim] = x[..., :self.bigram_dim] + x0_bigram * bigram_lambdas[0]
        x0_inject = tuple(x0 * x0_lambdas[i] for i in range(self.num_layers))
        bg_inject = (None,) + tuple(x0_bigram * bigram_lambdas[i] for i in range(1, self.num_layers))
        skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(
            self.skip_gate(x0[..., :self.skip_gate.weight.size(-1)])
        )

        cache = {0: x}
        for i in range(self.num_layers):
            is_paired = i in self.paired_head_layers
            yarn = self.yarn_paired_head if is_paired else self.yarn
            attn = self.attn_paired if is_paired else self.attn
            c_fc = mlp_fcs[i]
            c_proj = mlp_projs[i]
            mu = None

            if i == 6:
                x = x + skip_gate_out * cache[3]
            else:
                qkvo_w = attn_weights[i - (i > 6)]
                attn_in_normed = norm(cache.get(7, x))
                B = 1

                if i == self.num_layers - 1:
                    cache[9] = x
                    mu = self.forward_mudd(x, 0, 14)
                    v_mudd = (mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * x).view(B, T, self.num_heads, self.head_dim)
                    x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[7]
                    ve_gate = torch.cat([mu[6], mu[7]], dim=-1).repeat_interleave(
                        self.num_heads // 2, dim=-1
                    ).unsqueeze(-1)
                    ve_view = ve[i].view(B, T, self.num_heads, self.head_dim)
                    aux_v = (ve_gate * ve_view + v_mudd).view(B, T, -1)
                elif ve[i] is not None:
                    gate_in = torch.cat([attn_in_normed[..., :6], ve[i][None, ..., :6]], dim=-1)
                    ve_gate_out = 2 * torch.sigmoid(F.linear(gate_in, ve_gates[i])).view(B, T, self.num_heads, 1)
                    ve_view = ve[i].view(B, T, self.num_heads, self.head_dim)
                    aux_v = (ve_gate_out * ve_view).view(B, T, -1)
                else:
                    aux_v = None

                attn_args = AttnArgs(
                    sa_lambdas=sa_lambdas[i], doc_splits=doc_splits, bm_size=bm_sizes[i],
                    yarn=yarn, key_offset=key_offset[i], attn_gate_w=attn_gates[i],
                    aux_v=aux_v, xsa_alpha=xsa_alphas[i],
                )
                attn_out = attn(attn_in_normed, attn_args, qkvo_w)

                if mu is not None:
                    x = mu[8] * x + mu[9] * attn_out + mu[10] * cache[0]
                    x[..., :self.bigram_dim] = x[..., :self.bigram_dim] + mu[11] * x0_bigram
                else:
                    x = resid_lambdas_attn[i] * x + post_lambdas_attn[i] * attn_out + x0_inject[i]
                    if bg_inject[i] is not None:
                        x[..., :self.bigram_dim] = x[..., :self.bigram_dim] + bg_inject[i]

            normed = norm(x)
            mlp_out = _relu_sq_mlp(normed, c_fc, c_proj)
            if mu is not None:
                x = mu[12] * x + mu[13] * mlp_out
            else:
                x = resid_lambdas_mlp[i] * x + post_lambdas_mlp[i] * mlp_out

            if i in self.cache_layers:
                cache[i] = x

        mu = self.forward_mudd(x, 1, 5)
        ve_bank0 = ve[1][None].to(dtype=x.dtype)
        x = x + mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * cache[9] + mu[3] * ve_bank0 + mu[4] * cache[3]

        x = norm(x)[0]
        w = self.lm_head.weight.type_as(x)
        return NC.chunked_logits(x, lambda h: 23 * torch.sigmoid((h @ w + 5) / 7.5))


def load(ckpt_dir: str, device) -> NC.Model:
    dev = torch.device(device)
    sd, meta = NC.load_ckpt(ckpt_dir)
    L = meta["num_layers"]
    pad_size = sd["scalars"].numel() - (2 * L + 2)
    mudd_dim = sd["mudd_w1"].size(1)
    model = GPT(
        vocab_size=meta["vocab_size"], num_layers=L, num_heads=meta["num_heads"],
        head_dim=meta["head_dim"], model_dim=meta["model_dim"],
        bigram_vocab_size=meta["bigram_vocab_size"],
        bigram_dim=meta.get("bigram_dim", sd["bigram_embed.weight"].size(1)),
        bigram_sign_table_rows=meta.get("bigram_sign_table_rows", sd["bigram_sign_table"].size(0)),
        ws_short=meta.get("ws_short", CONTEXT), ws_long=meta.get("ws_long", CONTEXT),
        yarn_cfg=meta.get("yarn"), yarn_paired_cfg=meta.get("yarn_paired_head"),
        pad_size=pad_size, mudd_dim=mudd_dim,
    ).to(dev)
    dtypes = meta.get("dtypes", {})
    cast_sd = {}
    for k, v in sd.items():
        dt = getattr(torch, dtypes.get(k, "bfloat16" if v.dtype == torch.bfloat16 else "float32"))
        cast_sd[k] = v.to(device=dev, dtype=dt)
    model.load_state_dict(cast_sd, strict=True)
    model.eval()

    def logits_fn(ids: Tensor) -> Tensor:
        if ids.size(0) == 1:
            return model.logits_1d(ids[0])[None]
        return torch.stack([model.logits_1d(seq) for seq in ids], dim=0)

    return NC.Model(logits_fn, CONTEXT, ckpt_dir, dev, module=model)


def _cpu_check_tiny(out: str, tok: str):
    torch.manual_seed(0)
    V, L, H, hd, D, bgV, bgD = NC.VOCAB, 11, 6, 16, 96, 4096, 32
    m = GPT(vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, model_dim=D,
            bigram_vocab_size=bgV, bigram_dim=bgD, bigram_sign_table_rows=256, mudd_dim=16)
    for name, p in m.named_parameters():
        if p.dtype == torch.float32:
            nn.init.normal_(p, mean=0.5, std=0.1)
        else:
            p.data = (torch.randn_like(p, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    m.bigram_sign_table.copy_(torch.randn_like(m.bigram_sign_table, dtype=torch.float32).sign().to(torch.bfloat16))
    sd = m.state_dict()
    meta = dict(
        vocab_size=V, num_layers=L, num_heads=H, head_dim=hd, model_dim=D,
        bigram_vocab_size=bgV, bigram_dim=bgD, bigram_sign_table_rows=256,
        ws_short=CONTEXT, ws_long=CONTEXT,
        yarn=dict(angular_freq=m.yarn.angular_freq.tolist(), attn_scale=m.yarn.attn_scale),
        yarn_paired_head=dict(angular_freq=m.yarn_paired_head.angular_freq.tolist(),
                              attn_scale=m.yarn_paired_head.attn_scale),
        dtypes={k: str(v.dtype).replace("torch.", "") for k, v in sd.items()},
    )
    NC.save_ckpt(out, sd, meta, tok)
