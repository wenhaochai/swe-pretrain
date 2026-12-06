"""SWE-PreTrain scoring interface for the speedrun #57 port (2026-01-04_MixedPrecisionInterweavedOptimizer) under the 32K lock.

The model classes are copied from orig_train.py (logged in records/track_1_short/
2026-01-04_MixedPrecisionInterweavedOptimizer/41f606b6-1b9c-46a3-b46e-2beff1521d18.txt). Partial key offset on layers
(3, 10) uses an out-of-place copy of k[:, :-1] to match torch.compile's functionalized slice_scatter in training.
Scoring uses per-document causal F.scaled_dot_product_attention (NC.doc_causal_sdpa over NC.pack_chunk_doc_splits) and
NC.chunked_logits. Context = 32768 (RULE_32K.md).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import swe_pretrain_common as NC

CONTEXT = 32768
BLOCK_SIZE = 128
WS_32K = 256  # 256 * 128 = 32,768


def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))


class CastedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, use_fp8=False, x_s=1.0, w_s=1.0, grad_s=1.0):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x: Tensor):
        return F.linear(x, self.weight.type_as(x))


class Yarn(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.reset()

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim // 4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim // 4)])
        t = torch.arange(self.max_seq_len, dtype=torch.float32)
        theta = torch.outer(t, angular_freq)
        self.cos = nn.Buffer(theta.cos().to(torch.bfloat16), persistent=False)
        self.sin = nn.Buffer(theta.sin().to(torch.bfloat16), persistent=False)
        self.angular_freq = angular_freq
        self.attn_scale = 0.1
        self.apply(3, WS_32K)

    def apply(self, old_window: int, new_window: int, alpha: int = 1, beta: int = 32):
        rotations = BLOCK_SIZE * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq = self.angular_freq * (scaling_factor + interpolation_weight * (1 - scaling_factor))
        t = torch.arange(self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device)
        theta = torch.outer(t, self.angular_freq)
        self.cos.copy_(theta.cos())
        self.sin.copy_(theta.sin())
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1


def rotary(x_BTHD: Tensor, cos: Tensor, sin: Tensor):
    T = x_BTHD.size(-3)
    cos, sin = cos[None, :T, None, :], sin[None, :T, None, :]
    x1, x2 = x_BTHD.chunk(2, dim=-1)
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat((y1, y2), 3)


@dataclass
class AttnArgs:
    ve: torch.Tensor
    sa_lambdas: torch.Tensor
    doc_splits: list[int]
    window: int
    cos: torch.Tensor
    sin: torch.Tensor
    attn_scale: float
    key_offset: bool
    attn_gate_w: torch.Tensor
    ve_gate_w: torch.Tensor


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.hdim = num_heads * head_dim
        assert self.hdim == self.dim
        self.qkvo_w = nn.Parameter(torch.empty(self.dim * 4, self.hdim, dtype=torch.bfloat16))

    def forward(self, x: Tensor, attn_args: AttnArgs):
        B, T = x.size(0), x.size(1)
        cos, sin = attn_args.cos, attn_args.sin
        ve, sa_lambdas, key_offset = attn_args.ve, attn_args.sa_lambdas, attn_args.key_offset
        attn_gate_w, ve_gate_w = attn_args.attn_gate_w, attn_args.ve_gate_w

        q, k, v = (
            F.linear(x, sa_lambdas[0] * self.qkvo_w[: self.dim * 3].type_as(x))
            .view(B, T, 3 * self.num_heads, self.head_dim)
            .chunk(3, dim=-2)
        )
        q, k = norm(q), norm(k)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        if key_offset and T > 1:
            # Out-of-place shift matches torch.compile functionalized slice_scatter in training
            k_prev = k[:, :-1].clone()
            k = k.clone()
            k[:, 1:, :, self.head_dim // 4 : self.head_dim // 2] = k_prev[:, :, :, self.head_dim // 4 : self.head_dim // 2]
            k[:, 1:, :, 3 * self.head_dim // 4 :] = k_prev[:, :, :, 3 * self.head_dim // 4 :]
        if ve is not None:
            ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T, self.num_heads, 1)
            v = v + ve_gate_out * ve.view_as(v)

        # SWE-PreTrain: right-padded per-document causal SDPA matches cu_seqlens without token-dependent backend switching
        y = NC.doc_causal_sdpa(q, k, v, attn_args.doc_splits, attn_args.window, attn_args.attn_scale)
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w)).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, sa_lambdas[1] * self.qkvo_w[self.dim * 3 :].type_as(y))
        return y


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.c_fc = nn.Parameter(torch.empty(hdim, dim, dtype=torch.bfloat16))
        self.c_proj = nn.Parameter(torch.empty(hdim, dim, dtype=torch.bfloat16))

    def forward(self, x: Tensor):
        x = F.linear(x, self.c_fc.type_as(x))
        x = F.relu(x).square()
        x = F.linear(x, self.c_proj.T.type_as(x))
        return x


class Block(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, num_heads, layer_idx) if layer_idx != 6 else None
        self.mlp = MLP(dim)

    def forward(self, x: Tensor, attn_args: AttnArgs):
        if self.attn is not None:
            x = x + self.attn(norm(x), attn_args)
        if self.mlp is not None:
            x = x + self.mlp(norm(x))
        return x


def next_multiple_of_n(v: float | int, *, n: int):
    return next(x for x in range(n, int(v) + 1 + n, n) if x >= v)


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int = NC.VOCAB,
        num_layers: int = 11,
        num_heads: int = 6,
        head_dim: int = 128,
        model_dim: int = 768,
        max_seq_len: int = CONTEXT,
        world_size: int = 8,
    ):
        super().__init__()
        self.num_layers = num_layers
        vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.smear_gate = CastedLinear(12, 1)
        self.skip_gate = CastedLinear(12, 1)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        self.attn_gate_bank = nn.Parameter(torch.zeros(10, num_heads, 12, dtype=torch.bfloat16))
        self.ve_gate_bank = nn.Parameter(torch.zeros(5, num_heads, 12, dtype=torch.bfloat16))
        self.blocks = nn.ModuleList([Block(model_dim, head_dim, num_heads, i) for i in range(num_layers)])
        self.yarn = Yarn(head_dim, max(max_seq_len, CONTEXT))
        self.lm_head = CastedLinear(model_dim, vocab_size)
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers))
        pad = (-num_layers * 3 - 3) % world_size
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    1.1 * torch.ones(num_layers),
                    *[torch.tensor([0.5, 1.0]) for _ in range(num_layers)],
                    torch.zeros(1),
                    0.5 * torch.ones(1),
                    -1.5 * torch.ones(1),
                    torch.ones(pad),
                ]
            )
        )
        self.split_embed = True


def logits_full(model: GPT, ids: Tensor) -> Tensor:
    out = []
    window = WS_32K * BLOCK_SIZE
    for idx in ids:
        doc_splits = NC.pack_chunk_doc_splits(idx)
        skip_connections = []
        skip_in = [3]
        skip_out = [6]
        x_backout = None
        backout_layer = 7

        resid_lambdas = model.scalars[: 1 * model.num_layers]
        x0_lambdas = model.x0_lambdas
        sa_lambdas = model.scalars[1 * model.num_layers : 3 * model.num_layers].view(-1, 2)
        smear_lambda = model.scalars[3 * model.num_layers]
        backout_lambda = model.scalars[3 * model.num_layers + 1]
        skip_lambda = model.scalars[3 * model.num_layers + 2]

        key_offset = [i in (3, 10) for i in range(model.num_layers)]

        if model.split_embed:
            x = model.embed(idx)
        else:
            x = F.embedding(idx, model.lm_head.weight)
        ve = [value_embed(idx) for value_embed in model.value_embeds]
        ve = [ve[1], ve[2]] + [None] * (model.num_layers - 5) + [ve[0], ve[1], ve[2]]

        smear_gate_out = smear_lambda * torch.sigmoid(model.smear_gate(x[1:, : model.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        ag = [w.bfloat16() for w in model.attn_gate_bank.unbind(0)]
        veg = [w.bfloat16() for w in model.ve_gate_bank.unbind(0)]
        attn_gates = ag[:6] + [None] + ag[6:]
        ve_gates = [veg[0], veg[1]] + [None] * (model.num_layers - 5) + [veg[2], veg[3], veg[4]]

        for i in range(model.num_layers):
            attn_args = AttnArgs(
                ve=ve[i],
                sa_lambdas=sa_lambdas[i],
                doc_splits=doc_splits,
                window=window,
                cos=model.yarn.cos,
                sin=model.yarn.sin,
                attn_scale=model.yarn.attn_scale,
                key_offset=key_offset[i],
                attn_gate_w=attn_gates[i],
                ve_gate_w=ve_gates[i],
            )
            if i in skip_out:
                skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(
                    model.skip_gate(x0[..., : model.skip_gate.weight.size(-1)])
                )
                x = x + skip_gate_out * skip_connections.pop()
            if i == 0:
                x = (resid_lambdas[0] + x0_lambdas[0]) * x
            else:
                x = resid_lambdas[i] * x + x0_lambdas[i] * x0
            x = model.blocks[i](x, attn_args)
            if i in skip_in:
                skip_connections.append(x)
            if i == backout_layer:
                x_backout = x

        x = x - backout_lambda * x_backout
        x = norm(x)
        logits = NC.chunked_logits(x[0], lambda h: 23 * torch.sigmoid((model.lm_head(h) + 5) / 7.5))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir: str, device) -> NC.Model:
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(**meta["gpt_config"]).to(device)
    for m in model.modules():
        if isinstance(m, (nn.Embedding, nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
    model.split_embed = bool(meta.get("split_embed", True))
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=device, dtype=p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out: str, tok: str):
    cfg = dict(vocab_size=NC.VOCAB, num_layers=11, num_heads=2, head_dim=16, model_dim=32, max_seq_len=CONTEXT, world_size=8)
    m = GPT(**cfg)
    for m_sub in m.modules():
        if isinstance(m_sub, (nn.Embedding, nn.Linear)):
            m_sub.weight.data = m_sub.weight.data.bfloat16()
    m.attn_gate_bank.data = m.attn_gate_bank.data.bfloat16()
    m.ve_gate_bank.data = m.ve_gate_bank.data.bfloat16()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, dtype=torch.float32) * 0.02)
    NC.save_ckpt(out, m.state_dict(), dict(gpt_config=cfg, split_embed=True, steps=0, train_seconds=0.0), tok)
