"""SWE-PreTrain scoring interface for the speedrun #37 port (2025-09-27_BF16CE) under the 32K lock.

The model classes are copied from orig_train.py (logged in records/track_1_short/2025-09-27_BF16CE/
08c0770f-17fc-44cd-971d-734a7a28a3e3.txt). In eval mode (self.training == False), orig_train.py computes bf16 lm_head
logits, applies bf16 softcap `sigmoid(logits / 7.5) * 30.0`, and casts to float32 (`logits_for_loss = logits.float()`).
Scoring matches this exact eval computation via NC.chunked_logits. Context = 32768.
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
    attn_mask: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    attn_scale: float


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.hdim = num_heads * head_dim
        assert self.hdim == self.dim
        self.qkvo_w = nn.Parameter(torch.empty(self.hdim, self.dim * 4))
        self.attn_gate = CastedLinear(12, num_heads)

    def forward(self, x: Tensor, attn_args: AttnArgs):
        B, T = x.size(0), x.size(1)
        cos, sin = attn_args.cos, attn_args.sin
        ve, sa_lambdas = attn_args.ve, attn_args.sa_lambdas

        qkvo = self.qkvo_w.view(4, self.hdim, self.dim)
        q, k, v = (
            F.linear(x, qkvo[:3].flatten(end_dim=1).type_as(x))
            .view(B, T, 3 * self.num_heads, self.head_dim)
            .chunk(3, dim=-2)
        )
        q, k = norm(q), norm(k)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        if ve is not None:
            v = sa_lambdas[0] * v + sa_lambdas[1] * ve.view_as(v)
        else:
            v = sa_lambdas[0] * v

        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if attn_args.attn_mask is None:
            y = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=attn_args.attn_scale)
        else:
            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_args.attn_mask, scale=attn_args.attn_scale)
        y = y.transpose(1, 2)
        y = y * torch.sigmoid(self.attn_gate(x[..., : self.attn_gate.weight.size(-1)])).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, qkvo[3].type_as(y))
        return y


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.c_fc = nn.Parameter(torch.empty(dim, hdim))
        self.c_proj = nn.Parameter(torch.empty(dim, hdim))

    def forward(self, x: Tensor):
        x = F.linear(x, self.c_fc.T.type_as(x))
        x = F.relu(x).square()
        x = F.linear(x, self.c_proj.type_as(x))
        return x


class Block(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, num_heads) if layer_idx not in [0, 7] else None
        self.mlp = MLP(dim) if layer_idx != 0 else None

    def forward(self, x: Tensor, x0: Tensor, lambdas: Tensor, attn_args: AttnArgs):
        x = lambdas[0] * x + lambdas[1] * x0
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
        num_layers: int = 12,
        num_heads: int = 6,
        head_dim: int = 128,
        model_dim: int = 768,
        max_seq_len: int = CONTEXT,
        world_size: int = 8,
    ):
        super().__init__()
        vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.smear_gate = CastedLinear(12, 1)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        self.blocks = nn.ModuleList([Block(model_dim, head_dim, num_heads, i) for i in range(num_layers)])
        self.yarn = Yarn(head_dim, max(max_seq_len, 65536))
        self.lm_head = CastedLinear(model_dim, vocab_size)
        pad = (-num_layers * 6) % world_size
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    -1.5 * torch.ones(num_layers),
                    *[torch.tensor([1.0, 0.0]) for _ in range(num_layers)],
                    *[torch.tensor([0.5, 0.5]) for _ in range(num_layers)],
                    torch.zeros(num_layers),
                    torch.ones(pad),
                ]
            )
        )


def _build_doc_mask(idx: Tensor, window: int = CONTEXT) -> Tensor:
    T = idx.numel()
    docs = NC.pack_chunk_doc_ids(idx)  # SWE-PreTrain: break on BOS (128000) and after EOS (128001)
    q_idx = torch.arange(T, device=idx.device)[:, None]
    kv_idx = torch.arange(T, device=idx.device)[None, :]
    return (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx]) & (q_idx - kv_idx <= window)


def _bf16_softcap_head(model: GPT, h: Tensor) -> Tensor:
    logits = model.lm_head(h)
    return torch.sigmoid(logits / logits.new_tensor(7.5)) * logits.new_tensor(30.0)


def logits_full(model: GPT, ids: Tensor) -> Tensor:
    out = []
    for idx in ids:
        attn_mask = _build_doc_mask(idx, WS_32K * BLOCK_SIZE)
        ve = [value_embed(idx) for value_embed in model.value_embeds]
        ve = [None, ve[1], ve[2]] + [None] * (len(model.blocks) - 6) + [ve[0], ve[1], ve[2]]
        x = model.embed(idx)
        smear_lambda = model.scalars[5 * len(model.blocks)]
        smear_gate_out = smear_lambda * torch.sigmoid(model.smear_gate(x[1:, : model.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        skip_connections = []
        n = len(model.blocks) // 2
        skip_weights = model.scalars[:n]
        lambdas = model.scalars[1 * len(model.blocks) : 3 * len(model.blocks)].view(-1, 2)
        sa_lambdas = model.scalars[3 * len(model.blocks) : 5 * len(model.blocks)].view(-1, 2)
        for i in range(1, len(model.blocks)):
            attn_args = AttnArgs(
                ve=ve[i],
                sa_lambdas=sa_lambdas[i],
                attn_mask=attn_mask,
                cos=model.yarn.cos,
                sin=model.yarn.sin,
                attn_scale=model.yarn.attn_scale,
            )
            if i >= n and i < 11:
                gate = torch.sigmoid(skip_weights[i - n])
                x = x + gate * skip_connections.pop()
            x = model.blocks[i](x, x0, lambdas[i], attn_args)
            if i < n:
                skip_connections.append(x)
        x = norm(x)
        logits = NC.chunked_logits(x[0], lambda h: _bf16_softcap_head(model, h))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir: str, device) -> NC.Model:
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(**meta["gpt_config"]).to(device)
    for m in model.modules():
        if isinstance(m, (nn.Embedding, nn.Linear)):
            m.bfloat16()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=device, dtype=p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out: str, tok: str):
    cfg = dict(vocab_size=NC.VOCAB, num_layers=12, num_heads=2, head_dim=16, model_dim=32, max_seq_len=CONTEXT, world_size=8)
    m = GPT(**cfg)
    for m_sub in m.modules():
        if isinstance(m_sub, (nn.Embedding, nn.Linear)):
            m_sub.bfloat16()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, dtype=torch.float32) * 0.02)
    NC.save_ckpt(out, m.state_dict(), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
