"""SWE-PreTrain scoring interface for the speedrun #18 port (2025-01-04_SoftCap).
The model classes are copied from orig_train.py (logged in
records/track_1_short/2025-01-04_SoftCap/31d6c427-f1f7-4d8a-91be-a67b5dcd13fd.txt);
scoring replaces flex_attention(..., block_mask) with
F.scaled_dot_product_attention(..., attn_mask=<dense bool mask>) built from the same document-causal rule
(causal & same document, window 32768 under the 32K lock). Context = 32768."""
import torch
from torch import Tensor, nn
import torch.nn.functional as F

import swe_pretrain_common as NC

CONTEXT = 32768  # SWE-PreTrain 32K lock


def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))


class CastedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x: Tensor):
        return F.linear(x, self.weight.type_as(x))


class Rotary(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 65536):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)])
        t = torch.arange(max_seq_len, dtype=torch.float32)
        theta = torch.einsum("i,j -> ij", t, angular_freq)
        self.cos = nn.Buffer(theta.cos(), persistent=False)
        self.sin = nn.Buffer(theta.sin(), persistent=False)

    def forward(self, x: Tensor):
        cos, sin = self.cos[None, :x.size(-3), None, :], self.sin[None, :x.size(-3), None, :]
        x1, x2 = x.float().chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.c_q = CastedLinear(dim, dim)
        self.c_k = CastedLinear(dim, dim)
        self.c_v = CastedLinear(dim, dim)
        self.lambdas = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.rotary = Rotary(dim // num_heads)
        self.c_proj = CastedLinear(dim, dim)
        self.c_proj.weight.data.zero_()

    def forward(self, x: Tensor, ve: Tensor | None, attn_mask: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.c_q(x).view(B, T, self.num_heads, -1)
        k = self.c_k(x).view(B, T, self.num_heads, -1)
        v = self.c_v(x).view(B, T, self.num_heads, -1)
        if ve is not None:
            v = self.lambdas[0] * v + self.lambdas[1] * ve.view_as(v)
        else:
            v = self.lambdas[0] * v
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

    def forward(self, x: Tensor):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, use_attn: bool = True):
        super().__init__()
        self.attn = CausalSelfAttention(model_dim, num_heads) if use_attn else None
        self.mlp = MLP(model_dim)
        self.lambdas = nn.Parameter(torch.tensor([1., 0.]))

    def forward(self, x: Tensor, ve: Tensor | None, x0: Tensor, attn_mask: Tensor):
        x = self.lambdas[0] * x + self.lambdas[1] * x0
        if self.attn is not None:
            x = x + self.attn(norm(x), ve, attn_mask)
        x = x + self.mlp(norm(x))
        return x


class ValueEmbedding(nn.Module):
    def __init__(self, vocab_size: int, model_dim: int):
        super().__init__()
        self.embed = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])

    def forward(self, inputs: Tensor) -> list[Tensor | None]:
        ve = [emb(inputs).bfloat16() for emb in self.embed]
        ve = [ve[0], ve[1], ve[2], None, None, None, None, None, None, ve[0], ve[1], ve[2]]
        return ve


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.blocks = nn.ModuleList([Block(model_dim, num_heads, use_attn=(i != 7)) for i in range(num_layers)])
        self.value_embeds = ValueEmbedding(vocab_size, model_dim)
        self.lm_head = CastedLinear(model_dim, vocab_size)
        self.lm_head.weight.data.zero_()
        self.num_encoder_layers = num_layers // 2
        self.num_decoder_layers = num_layers - self.num_encoder_layers
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers))


def logits_full(model: GPT, ids: Tensor) -> Tensor:
    out = []
    for inputs in ids:  # the recipe's forward takes one 1D sequence (batch 1)
        docs = (inputs == NC.BOS).cumsum(0)
        S = len(inputs)
        q_idx = torch.arange(S, device=inputs.device)[:, None]
        kv_idx = torch.arange(S, device=inputs.device)[None, :]
        mask = (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx])  # 32K lock: full causal within document

        x0 = norm(model.embed(inputs[None]).bfloat16())
        x = x0
        ve = model.value_embeds(inputs)
        ve_enc, ve_dec = ve[:model.num_encoder_layers], ve[model.num_encoder_layers:]

        skip_connections = []
        for i in range(model.num_encoder_layers):
            x = model.blocks[i](x, ve_enc[i], x0, mask)
            skip_connections.append(x)
        for i in range(model.num_decoder_layers):
            x = x + model.skip_weights[i] * skip_connections.pop()
            x = model.blocks[model.num_encoder_layers + i](x, ve_dec[i], x0, mask)

        x = norm(x)
        logits = NC.chunked_logits(x[0], lambda h: 15 * torch.tanh(model.lm_head(h) / 15))
        out.append(logits)
    return out[0][None] if len(out) == 1 else torch.stack(out)


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    model = GPT(**meta["gpt_config"]).to(device)
    for m in model.modules():  # the recipe's dtypes: bf16 embeddings, fp32 blocks/lm_head/scalars
        if isinstance(m, nn.Embedding):
            m.bfloat16()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(p.dtype))
    model.eval()
    return NC.Model(lambda ids: logits_full(model, ids), CONTEXT, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = dict(vocab_size=NC.VOCAB, num_layers=12, num_heads=2, model_dim=32)
    m = GPT(**cfg)
    for p in m.parameters():  # random weights test all 12 layers (incl. skipped attn at layer 7) and 3 value embeds
        torch.nn.init.normal_(p, std=0.02)
    NC.save_ckpt(out, NC.strip_prefix(m.state_dict()), dict(gpt_config=cfg, steps=0, train_seconds=0.0), tok)
