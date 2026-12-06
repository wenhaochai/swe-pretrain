"""SWE-PreTrain scoring interface for the speedrun #28 port (2025-08-23_SparseAttnGate).
The model classes are copied from orig_train.py (records/track_1_short/2025-08-23_SparseAttnGate/
020630eb-2191-4ba2-9ee4-4cdc94316943.txt). In eval mode (self.training == False) CastedLinear (including the
per-head sparse attention gate `dampen`), merged qkvo_w, and transposed MLP parameters (c_fc, c_proj) run bf16 F.linear
without FP8, CausalSelfAttention replaces flex_attention(..., block_mask, scale=0.12) with
F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>, scale=0.12) implementing the identical
document-causal mask (both long and short windows = 32768 under the 32K lock), and lm_head + softcap
(`30 * sigmoid(logits / 7.5)`) runs via NC.chunked_logits. Context = 32768."""
import torch
from torch import Tensor, nn
import torch.nn.functional as F

import swe_pretrain_common as NC

CONTEXT = 32768  # SWE-PreTrain 32K lock


def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))


class CastedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, use_fp8=False, x_s=1.0, w_s=1.0, grad_s=1.0, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.use_fp8 = use_fp8
        self.x_s = x_s
        self.w_s = w_s
        self.grad_s = grad_s

    def reset_parameters(self) -> None:
        std = 0.5 * (self.in_features ** -0.5)
        bound = (3 ** 0.5) * std
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)

    def forward(self, x: Tensor):
        bias = self.bias.type_as(x) if self.bias is not None else None
        return F.linear(x, self.weight.type_as(x), bias)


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
        cos, sin = self.cos[None, :x_BTHD.size(-3), None, :], self.sin[None, :x_BTHD.size(-3), None, :]
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, head_dim: int = 128, dampen_factor: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dampen_factor = dampen_factor
        hdim = num_heads * head_dim
        assert hdim == dim, "num_heads * head_dim must equal model_dim"
        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std
        self.qkvo_w = nn.Parameter(torch.empty(4, hdim, dim))
        with torch.no_grad():
            self.qkvo_w[:3].uniform_(-bound, bound)
            self.qkvo_w[3].zero_()
        self.rotary = Rotary(head_dim, max_seq_len)
        self.attn_scale = 0.12
        self.dampen = CastedLinear(dim // dampen_factor, num_heads)
        self.dampen.weight.detach().zero_()

    def forward(self, x: Tensor, ve: Tensor | None, lambdas: Tensor, attn_mask: Tensor):
        B, T, d_model = x.size(0), x.size(1), x.size(-1)
        gate = torch.sigmoid(self.dampen(x[..., : d_model // self.dampen_factor])).view(B, T, self.num_heads, 1)
        q, k, v = F.linear(x, self.qkvo_w[:3].flatten(end_dim=1).type_as(x)).view(B, T, 3 * self.num_heads, self.head_dim).chunk(3, dim=-2)
        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        if ve is not None:
            v = lambdas[0] * v + lambdas[1] * ve.view_as(v)
        else:
            v = lambdas[0] * v
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=attn_mask, scale=0.12).transpose(1, 2)
        y = y.view(B, T, self.num_heads, self.head_dim)
        y = y * gate
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, self.qkvo_w[3].type_as(y))
        return y


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.c_fc = nn.Parameter(torch.empty(dim, hdim))
        self.c_proj = nn.Parameter(torch.empty(dim, hdim))
        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std
        with torch.no_grad():
            self.c_fc.uniform_(-bound, bound)
            self.c_proj.zero_()

    def forward(self, x: Tensor):
        x = F.linear(x, self.c_fc.T.type_as(x))
        x = F.relu(x).square()
        x = F.linear(x, self.c_proj.type_as(x))
        return x


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, layer_idx: int,
                 head_dim: int = 128, dampen_factor: int = 64):
        super().__init__()
        self.attn = (CausalSelfAttention(dim, num_heads, max_seq_len, head_dim=head_dim, dampen_factor=dampen_factor)
                     if layer_idx != 7 else None)
        self.mlp = MLP(dim)

    def forward(self, x: Tensor, ve: Tensor | None, x0: Tensor, lambdas: Tensor, sa_lambdas: Tensor, attn_mask: Tensor):
        x = lambdas[0] * x + lambdas[1] * x0
        if self.attn is not None:
            x = x + self.attn(norm(x), ve, sa_lambdas, attn_mask)
        x = x + self.mlp(norm(x))
        return x


def next_multiple_of_n(v: float | int, *, n: int):
    return next(x for x in range(n, int(v) + 1 + n, n) if x >= v)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, model_dim: int, max_seq_len: int,
                 head_dim: int = 128, dampen_factor: int = 64, scalars_len: int | None = None):
        super().__init__()
        vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        self.blocks = nn.ModuleList([
            Block(model_dim, num_heads, max_seq_len, i, head_dim=head_dim, dampen_factor=dampen_factor)
            for i in range(num_layers)
        ])
        self.lm_head = CastedLinear(model_dim, vocab_size, use_fp8=True,
                                    x_s=(model_dim ** 0.5) / 448, w_s=2 ** -9, grad_s=1 / 448)
        self.lm_head.weight.detach().zero_()
        assert num_layers % 2 == 0
        pad = ((-num_layers * 5) % 8) if scalars_len is None else (scalars_len - num_layers * 5)
        self.scalars = nn.Parameter(torch.cat([
            torch.ones(num_layers),
            *[torch.tensor([1.0, 0.0]) for _ in range(num_layers)],
            *[torch.tensor([0.5, 0.5]) for _ in range(num_layers)],
            torch.ones(pad),
        ]))


def logits_full(model: GPT, ids: Tensor) -> Tensor:
    out = []
    for input_seq in ids:  # the recipe's forward takes one 1D sequence (batch 1)
        doc_start = (input_seq == NC.BOS) | F.pad(input_seq[:-1] == NC.EOS, (1, 0), value=False)
        docs = doc_start.cumsum(0)
        S = len(input_seq)
        q_idx = torch.arange(S, device=input_seq.device)[:, None]
        kv_idx = torch.arange(S, device=input_seq.device)[None, :]
        mask = (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx])  # 32K lock: both long and short windows = 32768

        ve = [value_embed(input_seq) for value_embed in model.value_embeds]
        ve = [ve[0], ve[1], ve[2]] + [None] * (len(model.blocks) - 6) + [ve[0], ve[1], ve[2]]

        x = x0 = norm(model.embed(input_seq)[None])

        skip_connections = []
        skip_weights = model.scalars[:(len(model.blocks) // 2)]
        lambdas = model.scalars[1 * len(model.blocks): 3 * len(model.blocks)].view(-1, 2)
        sa_lambdas = model.scalars[3 * len(model.blocks): 5 * len(model.blocks)].view(-1, 2)

        n = len(model.blocks) // 2
        for i in range(len(model.blocks)):
            if i >= n:
                x = x + skip_weights[i - n] * skip_connections.pop()
            x = model.blocks[i](x, ve[i], x0, lambdas[i], sa_lambdas[i], mask)
            if i < n:
                skip_connections.append(x)

        x = norm(x)
        logits = NC.chunked_logits(x[0], lambda h: 30 * torch.sigmoid(model.lm_head(h).float() / 7.5))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    gcfg = dict(meta["gpt_config"])
    gcfg["max_seq_len"] = max(int(gcfg.get("max_seq_len", CONTEXT)), CONTEXT)
    model = GPT(**gcfg, scalars_len=int(state["scalars"].numel())).to(device)
    for m in model.modules():  # the recipe's dtypes: bf16 embeddings, fp32 blocks/lm_head/scalars
        if isinstance(m, nn.Embedding):
            m.bfloat16()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = dict(vocab_size=NC.VOCAB, num_layers=12, num_heads=2, head_dim=32, model_dim=64,
               max_seq_len=CONTEXT, dampen_factor=64)
    m = GPT(**cfg)
    for p in m.parameters():  # random weights test all 12 layers (incl. skipped attn at layer 7) and dampen gates
        torch.nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, NC.strip_prefix(m.state_dict()), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
