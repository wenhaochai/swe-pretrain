"""SWE-PreTrain scoring interface for the speedrun #1 port (2024-10-13_llmc, llm.c GPT-2 124M baseline).
The model classes are copied from orig_train.py (karpathy/llm.c 7ecd890, train_gpt2.py) with FLASH=1
(F.scaled_dot_product_attention(..., is_causal=True), omitting the unused [block_size, block_size] dense buffer);
logits_full() runs the same forward on all positions (the original forward evaluates lm_head only at the last token
when targets is None). Context = 32768 (32K context lock)."""
import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

import swe_pretrain_common as NC

CONTEXT = 32768  # SWE-PreTrain 32K lock


class NewGELU(nn.Module):
    """Careful there are a few versions of GeLU, this one is the exact one used by OpenAI"""
    def forward(self, input):
        return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.LLMC_RESIDUAL_SCALE_FLAG = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu   = NewGELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.LLMC_RESIDUAL_SCALE_FLAG = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = CONTEXT
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    init_seed: int = 42


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.LLMC_SKIP_INIT = 1
        self.transformer.wte.weight = self.lm_head.weight


def logits_full(model, idx):
    b, t = idx.size()
    assert t <= model.config.block_size, f"Cannot forward sequence of length {t}, block size is only {model.config.block_size}"
    pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)
    for block in model.transformer.h:
        x = block(x)
    x = model.transformer.ln_f(x)
    out = [NC.chunked_logits(x[i], model.lm_head) for i in range(b)]
    return out[0][None] if b == 1 else torch.stack(out)


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    cfg = GPTConfig(**meta["gpt_config"])
    model = GPT(cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    if device.type == "cuda":
        def fn(ids):  # the recipe trains under bf16 autocast
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return logits_full(model, ids)
    else:
        def fn(ids):
            return logits_full(model, ids)
    return NC.Model(fn, CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = dict(block_size=CONTEXT, vocab_size=NC.VOCAB, n_layer=2, n_head=2, n_embd=64)
    g = GPT(GPTConfig(**cfg))
    for p in g.parameters():
        torch.nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, NC.strip_prefix(g.state_dict()), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
