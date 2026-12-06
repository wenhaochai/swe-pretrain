"""SWE-PreTrain scoring interface for the speedrun #13 port (2024-11-24_WindowWarmup).
The model classes are copied from orig_train.py (logged in
records/track_1_short/2024-11-24_WindowWarmup/cf9e4571-c5fc-4323-abf3-a98d862ec6c8.txt);
the only change in the copy is replacing flex_attention(..., block_mask) with
F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>) built from the same document-causal rule
(causal & same document, window 32768 under the 32K lock). Context = 32768."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

import swe_pretrain_common as NC

CONTEXT = 32768  # SWE-PreTrain 32K lock


class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim = dim
        self.base = base
        self.inv_freq = None
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=x.device).float() / self.dim))
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq)
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)


class CastedLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = CastedLinear(self.n_embd, self.n_embd, bias=False)
        self.c_k = CastedLinear(self.n_embd, self.n_embd, bias=False)
        self.c_v = CastedLinear(self.n_embd, self.n_embd, bias=False)
        self.c_proj = CastedLinear(self.n_embd, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_()
        self.rotary = Rotary(self.head_dim)
        self.lamb = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, v1, block_mask):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        if v1 is None:
            v1 = v
        v = (1 - self.lamb) * v + self.lamb * v1.view_as(v)
        cos, sin = self.rotary(q)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=block_mask)
        y = y.transpose(1, 2).contiguous().view_as(x)
        y = self.c_proj(y)
        return y, v1


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = CastedLinear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = CastedLinear(4 * config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_()

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.lambdas = nn.Parameter(torch.tensor([1., 0.]))

    def forward(self, x, v1, x0, block_mask):
        x = self.lambdas[0] * x + self.lambdas[1] * x0
        x1, v1 = self.attn(F.rms_norm(x, (x.size(-1),)), v1, block_mask)
        x = x + x1
        x = x + self.mlp(F.rms_norm(x, (x.size(-1),)))
        return x, v1


@dataclass
class GPTConfig:
    vocab_size : int = 50304
    n_layer : int = 12
    n_head : int = 6
    n_embd : int = 768


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.num_encoder_layers = config.n_layer // 2
        self.num_decoder_layers = config.n_layer - self.num_encoder_layers
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers))

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ))
        self.lm_head = CastedLinear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight.data.zero_()


def logits_full(model, ids):
    out = []
    for idx in ids:  # the recipe's forward takes one flat sequence (batch 1)
        docs = (idx == NC.BOS).cumsum(0)
        S = len(idx)
        q_idx = torch.arange(S, device=idx.device)[:, None]
        kv_idx = torch.arange(S, device=idx.device)[None, :]
        mask = (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx])  # 32K lock: full causal within document
        x = model.transformer.wte(idx[None])
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        v1 = None
        skip_connections = []
        for i in range(model.num_encoder_layers):
            x, v1 = model.transformer.h[i](x, v1, x0, mask)
            skip_connections.append(x)
        for i in range(model.num_decoder_layers):
            x = x + model.skip_weights[i] * skip_connections.pop()
            x, v1 = model.transformer.h[model.num_encoder_layers + i](x, v1, x0, mask)
        x = F.rms_norm(x, (x.size(-1),))
        logits = NC.chunked_logits(x[0], lambda h: 30 * torch.tanh(model.lm_head(h) / 30))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(GPTConfig(**meta["gpt_config"]))
    model = model.to(device).bfloat16()  # the recipe's dtypes: bf16 model, fp32 CastedLinear weights
    for m in model.modules():
        if isinstance(m, CastedLinear):
            m.float()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = dict(vocab_size=NC.VOCAB, n_layer=2, n_head=2, n_embd=64)
    m = GPT(GPTConfig(**cfg))
    for p in m.parameters():  # random weights test all layers (recipe zero-inits lm_head and c_proj)
        torch.nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, NC.strip_prefix(m.state_dict()), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
