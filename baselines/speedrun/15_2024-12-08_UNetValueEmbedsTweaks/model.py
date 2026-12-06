"""SWE-PreTrain scoring interface for the speedrun #15 port (2024-12-08_UNetValueEmbedsTweaks).
The model classes are copied from orig_train.py (logged in
records/track_1_short/2024-12-08_UNetValueEmbedsTweaks/0069607b-aa90-49fd-9766-4368bcd168c4.txt);
the only change in the copy is replacing flex_attention(..., block_mask) with
F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>) built from the same document-causal rule
(causal & same document, window 32768 under the 32K lock). Context = 32768."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

import swe_pretrain_common as NC

CONTEXT = 32768  # SWE-PreTrain 32K lock


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class CastedLinear(nn.Linear):

    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        self.register_buffer('inv_freq', (1 / base) ** (torch.arange(0, dim, 2) / dim))
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.float())  # SWE-PreTrain: match torch.compile Triton fp32 outer before cos/sin
            self.seq_len_cached = seq_len
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        cos, sin = self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]
        x1, x2 = x.chunk(2, dim=3)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x)


class CausalSelfAttention(nn.Module):

    def __init__(self, dim, n_head):
        super().__init__()
        assert dim % n_head == 0
        self.n_head = n_head
        self.c_q = CastedLinear(dim, dim)
        self.c_k = CastedLinear(dim, dim)
        self.c_v = CastedLinear(dim, dim)
        self.lambdas = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.rotary = Rotary(dim // n_head)
        self.c_proj = CastedLinear(dim, dim)
        self.c_proj.weight.data.zero_()

    def forward(self, x: torch.Tensor, vi: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T = x.size(0), x.size(1)
        q = self.c_q(x).view(B, T, self.n_head, -1)
        k = self.c_k(x).view(B, T, self.n_head, -1)
        v = self.c_v(x).view(B, T, self.n_head, -1)
        v = self.lambdas[0] * v + self.lambdas[1] * vi.view_as(v)
        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view_as(x)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.c_fc = CastedLinear(dim, 4 * dim)
        self.c_proj = CastedLinear(4 * dim, dim)
        self.c_proj.weight.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config.n_embd, config.n_head)
        self.mlp = MLP(config.n_embd)
        self.lambdas = nn.Parameter(torch.tensor([1., 0.]))

    def forward(self, x: torch.Tensor, vi: torch.Tensor, x0: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = self.lambdas[0] * x + self.lambdas[1] * x0
        x = x + self.attn(norm(x), vi, attn_mask)
        x = x + self.mlp(norm(x))
        return x


@dataclass
class GPTConfig:
    vocab_size : int = 50304
    n_layer : int = 12
    n_head : int = 6
    n_embd : int = 768
    lm_head_softcap : int = 30


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_layer = config.n_layer
        self.lm_head_softcap = config.lm_head_softcap
        self.num_encoder_layers = config.n_layer // 2
        self.num_decoder_layers = config.n_layer - self.num_encoder_layers
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers))

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            vte = nn.Embedding(config.vocab_size, config.n_embd * self.num_encoder_layers),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ))
        self.lm_head = CastedLinear(config.n_embd, config.vocab_size)
        self.lm_head.weight.data.zero_()


def logits_full(model: GPT, ids: torch.Tensor) -> torch.Tensor:
    out = []
    for idx in ids:  # the recipe's forward takes one 1D sequence (batch 1)
        docs = (idx == NC.BOS).cumsum(0)
        S = len(idx)
        q_idx = torch.arange(S, device=idx.device)[:, None]
        kv_idx = torch.arange(S, device=idx.device)[None, :]
        mask = (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx])  # 32K lock: full causal within document

        x = model.transformer.wte(idx[None])
        x = norm(x)
        x0 = x
        vi = model.transformer.vte(idx[None]).chunk(model.num_encoder_layers, dim=-1)

        skip_connections = []
        for i in range(model.num_encoder_layers):
            x = model.transformer.h[i](x, vi[i], x0, mask)
            skip_connections.append(x)
        for i in range(model.num_decoder_layers):
            x = x + model.skip_weights[i] * skip_connections.pop()
            x = model.transformer.h[model.num_encoder_layers + i](x, vi[model.num_encoder_layers - 1 - i], x0, mask)

        x = norm(x)
        logits = NC.chunked_logits(
            x[0], lambda h: model.lm_head_softcap * torch.tanh(model.lm_head(h) / model.lm_head_softcap)
        )
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(GPTConfig(**meta["gpt_config"]))
    model = model.to(device).bfloat16()  # the recipe's dtypes: bf16 model/buffers, fp32 CastedLinear weights
    for m in model.modules():
        if isinstance(m, CastedLinear):
            m.float()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = dict(vocab_size=NC.VOCAB, n_layer=4, n_head=2, n_embd=32, lm_head_softcap=30)
    m = GPT(GPTConfig(**cfg))
    for p in m.parameters():  # random weights test encoder+decoder U-net value embeds
        torch.nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, NC.strip_prefix(m.state_dict()), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
