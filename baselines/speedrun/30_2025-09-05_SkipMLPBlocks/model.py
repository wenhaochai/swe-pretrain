"""SWE-PreTrain scoring interface for the speedrun #30 port (2025-09-05_SkipMLPBlocks) under the 32K lock.

The model classes are copied from orig_train.py (logged in records/track_1_short/2025-09-05_SkipMLPBlocks/
07e7ae76-b7d0-4481-b149-01e7d81b5ad4.txt). Training uses flash_attn_varlen_func with 32K document-causal windows and
FP8 lm_head; scoring uses F.scaled_dot_product_attention with the identical dense boolean document-causal + 32K window
mask, bf16 F.linear in eval mode (matching GPT.forward with self.training == False), and NC.chunked_logits for the
lm_head + softcap. Context = 32768 (RULE_32K.md).
"""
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


class Rotary(nn.Module):
    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)])
        t = torch.arange(max_seq_len, dtype=torch.float32)
        theta = torch.einsum("i,j -> ij", t, angular_freq)
        self.cos = nn.Buffer(theta.cos(), persistent=False)
        self.sin = nn.Buffer(theta.sin(), persistent=False)

    def forward(self, x_BTHD: Tensor):
        assert self.cos.size(0) >= x_BTHD.size(-3)
        cos, sin = self.cos[None, : x_BTHD.size(-3), None, :], self.sin[None, : x_BTHD.size(-3), None, :]
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, head_dim: int = 128):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        hdim = num_heads * head_dim
        assert hdim == dim, "num_heads * head_dim must equal model_dim"
        self.qkvo_w = nn.Parameter(torch.empty(4, hdim, dim))
        self.rotary = Rotary(head_dim, max_seq_len)
        self.attn_scale = 0.12
        self.attn_gate_dim = 12
        self.attn_gate = CastedLinear(self.attn_gate_dim, num_heads)

    def forward(self, x: Tensor, ve: Tensor | None, lambdas: Tensor, attn_mask: Tensor):
        B, T = x.size(0), x.size(1)
        q, k, v = (
            F.linear(x, self.qkvo_w[:3].flatten(end_dim=1).type_as(x))
            .view(B, T, 3 * self.num_heads, self.head_dim)
            .chunk(3, dim=-2)
        )
        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        if ve is not None:
            v = lambdas[0] * v + lambdas[1] * ve.view_as(v)
        else:
            v = lambdas[0] * v

        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask, scale=self.attn_scale)
        y = y.transpose(1, 2)
        y = y * torch.sigmoid(self.attn_gate(x[..., : self.attn_gate_dim])).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, self.qkvo_w[3].type_as(y))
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
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, layer_idx: int, head_dim: int = 128):
        super().__init__()
        self.attn = CausalSelfAttention(dim, num_heads, max_seq_len, head_dim=head_dim) if layer_idx != 7 else None
        SKIPPED_MLP_BLOCKS = [0, 12]
        self.mlp = None if layer_idx in SKIPPED_MLP_BLOCKS else MLP(dim)

    def forward(self, x: Tensor, ve: Tensor | None, x0: Tensor, lambdas: Tensor, sa_lambdas: Tensor, attn_mask: Tensor):
        x = lambdas[0] * x + lambdas[1] * x0
        if self.attn is not None:
            x = x + self.attn(norm(x), ve, sa_lambdas, attn_mask)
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
        max_seq_len = max(max_seq_len, CONTEXT)
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        self.blocks = nn.ModuleList([Block(model_dim, num_heads, max_seq_len, i, head_dim=head_dim) for i in range(num_layers)])
        self.lm_head = CastedLinear(model_dim, vocab_size)
        pad = (-num_layers * 5) % world_size
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    torch.ones(num_layers),
                    *[torch.tensor([1.0, 0.0]) for _ in range(num_layers)],
                    *[torch.tensor([0.5, 0.5]) for _ in range(num_layers)],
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


def logits_full(model: GPT, ids: Tensor) -> Tensor:
    out = []
    for idx in ids:
        attn_mask = _build_doc_mask(idx, WS_32K * BLOCK_SIZE)
        ve = [value_embed(idx) for value_embed in model.value_embeds]
        ve = [ve[0], ve[1], ve[2]] + [None] * (len(model.blocks) - 6) + [ve[0], ve[1], ve[2]]
        x = x0 = norm(model.embed(idx)[None])
        skip_connections = []
        n = len(model.blocks) // 2
        skip_weights = model.scalars[:n]
        lambdas = model.scalars[1 * len(model.blocks) : 3 * len(model.blocks)].view(-1, 2)
        sa_lambdas = model.scalars[3 * len(model.blocks) : 5 * len(model.blocks)].view(-1, 2)
        for i in range(len(model.blocks)):
            if i >= n:
                x = x + skip_weights[i - n] * skip_connections.pop()
            x = model.blocks[i](x, ve[i], x0, lambdas[i], sa_lambdas[i], attn_mask)
            if i < n:
                skip_connections.append(x)
        x = norm(x)
        logits = NC.chunked_logits(x[0], lambda h: 30 * torch.sigmoid(model.lm_head(h).float() / 7.5))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir: str, device) -> NC.Model:
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(**meta["gpt_config"]).to(device)
    for m in model.modules():
        if isinstance(m, nn.Embedding):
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
        if isinstance(m_sub, nn.Embedding):
            m_sub.bfloat16()
    with torch.no_grad():
        for p in m.parameters():
            nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, m.state_dict(), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
