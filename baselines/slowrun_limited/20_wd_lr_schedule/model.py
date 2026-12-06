"""SWE-PreTrain scoring interface for the slowrun limited #20 port (anti-phase WD schedule + sqrt LR warmdown,
qlabs-eng/slowrun 571b296e train.py). Model classes are copied from orig_train.py, replacing FA3 with
PyTorch causal SDPA so CPU and single-GPU scoring work without Hopper kernels. Context = 32768 (RULE_32K.md)."""
from dataclasses import asdict, dataclass
import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

import swe_pretrain_common as NC

DEPTH, N_EMBD, N_HEAD = 30, 1792, 14
MAX_SEQ_LEN = NC.CONTEXT_32K  # SWE-PreTrain: 32K context lock
WINDOW_PATTERN = "SSSL"
LOGIT_CAP = 10.0


def print0(s="", **kwargs):
    pass


def _sdpa_attention(q, k, v, window_size, enable_gqa):
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)
    Tq, Tk = q.size(2), k.size(2)
    window = window_size[0]
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    if Tq == 1:
        if 0 <= window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:, :], v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx
    if 0 <= window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)


@dataclass
class GPTConfig:
    sequence_len: int = MAX_SEQ_LEN
    vocab_size: int = NC.VOCAB
    n_layer: int = DEPTH
    n_head: int = N_HEAD
    n_kv_head: int = N_HEAD
    n_embd: int = N_EMBD
    window_pattern: str = WINDOW_PATTERN
    dropout: float = 0.0
    stoch_depth: float = 0.05
    use_iha: bool = True
    iha_mix_v: bool = True


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        self.attn_gate_channels = 12
        self.attn_gate = nn.Linear(self.attn_gate_channels, self.n_head, bias=False)
        self.use_iha = config.use_iha
        if self.use_iha:
            self.q_mix = nn.Parameter(torch.zeros(self.n_head, self.n_head))
            self.k_mix = nn.Parameter(torch.zeros(self.n_kv_head, self.n_kv_head))
            self.iha_mix_v = config.iha_mix_v
            if self.iha_mix_v:
                self.v_mix = nn.Parameter(torch.zeros(self.n_kv_head, self.n_kv_head))

    def _fuse_mix(self, weight, mix, H):
        d = self.head_dim
        return (mix @ weight.view(H, d, -1).flatten(1)).view_as(weight)

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        if self.use_iha:
            q = F.linear(x, self._fuse_mix(self.c_q.weight, self.q_mix, self.n_head)).view(B, T, self.n_head, self.head_dim)
            k = F.linear(x, self._fuse_mix(self.c_k.weight, self.k_mix, self.n_kv_head)).view(B, T, self.n_kv_head, self.head_dim)
            if self.iha_mix_v:
                v = F.linear(x, self._fuse_mix(self.c_v.weight, self.v_mix, self.n_kv_head)).view(B, T, self.n_kv_head, self.head_dim)
            else:
                v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        else:
            q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
            k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
            v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        y = y * torch.sigmoid(self.attn_gate(x[..., :self.attn_gate_channels])).unsqueeze(-1)
        y = y.contiguous().view(B, T, -1)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 256 * ((8 * config.n_embd // 3 + 255) // 256)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.resid_dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.drop_prob = config.stoch_depth * (layer_idx / max(config.n_layer - 1, 1))

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, padded_vocab, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.ve_projs = nn.ModuleDict({str(i): nn.Linear(config.n_embd, kv_dim, bias=False) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        self.encoder_layers = config.n_layer // 2
        self.skip_weights = nn.Parameter(torch.ones(self.encoder_layers))
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim, base=10000)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._dupe_layers = None
        self._dupe_loops = 0

    def set_dupe_layers(self, start, end, loops=2):
        assert start >= self.encoder_layers
        assert end <= self.config.n_layer
        self._dupe_layers = (start, end)
        self._dupe_loops = loops

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = 3**0.5 * self.config.n_embd**-0.5
        normal_std = self.config.n_embd ** -0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=normal_std)
            torch.nn.init.uniform_(block.mlp.c_gate.weight, -s, s)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=normal_std)
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
            torch.nn.init.zeros_(block.attn.attn_gate.weight)
            if block.attn.use_iha:
                torch.nn.init.eye_(block.attn.q_mix)
                torch.nn.init.eye_(block.attn.k_mix)
                if block.attn.iha_mix_v:
                    torch.nn.init.eye_(block.attn.v_mix)
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        for proj in self.ve_projs.values():
            torch.nn.init.uniform_(proj.weight, -s, s)
        self.skip_weights.fill_(1.0)
        head_dim = self.config.n_embd // self.config.n_head
        self.cos, self.sin = self._precompute_rotary(self.rotary_seq_len, head_dim, base=10000)
        if self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary(self, seq_len, head_dim, base=10000):
        device = self.transformer.wte.weight.device
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, config):
        # SWE-PreTrain: 32K context lock sets both long and short windows to 32,768
        long_w = short_w = config.sequence_len
        pattern = config.window_pattern.upper()
        char_to_w = {"L": (long_w, 0), "S": (short_w, 0)}
        sizes = [char_to_w[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        sizes[-1] = (long_w, 0)
        return sizes

    def _run_decoder_layers(self, x, x0, encoder_outputs, start, end, T):
        cos_sin = (self.cos[:, :T], self.sin[:, :T])
        for i in range(start, end):
            j = self.config.n_layer - 1 - i
            if 0 <= j < self.encoder_layers:
                x = x + self.skip_weights[i - self.encoder_layers] * encoder_outputs[j]
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i])
        return x

    def forward_hidden(self, idx):
        B, T = idx.size()
        x = norm(self.transformer.wte(idx))
        x0 = x
        cos_sin = (self.cos[:, :T], self.sin[:, :T])
        encoder_outputs = []
        for i in range(self.encoder_layers):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i])
            encoder_outputs.append(x)
        dupe = self._dupe_layers
        if dupe is None:
            x = self._run_decoder_layers(x, x0, encoder_outputs, self.encoder_layers, self.config.n_layer, T)
        else:
            x = self._run_decoder_layers(x, x0, encoder_outputs, self.encoder_layers, dupe[1], T)
            for _ in range(self._dupe_loops):
                x = self._run_decoder_layers(x, x0, encoder_outputs, dupe[0], dupe[1], T)
            x = self._run_decoder_layers(x, x0, encoder_outputs, dupe[1], self.config.n_layer, T)
        return norm(x)

    def forward(self, idx, logit_cap=LOGIT_CAP):
        x = self.forward_hidden(idx)
        B = x.size(0)
        V = self.config.vocab_size
        head = lambda h: (logit_cap * torch.tanh(self.lm_head(h)[..., :V].float() / logit_cap)
                          if logit_cap > 0 else self.lm_head(h)[..., :V].float())
        if B == 1:
            return NC.chunked_logits(x[0], head)[None]
        return torch.stack([NC.chunked_logits(x[b], head) for b in range(B)])


def _build_gpt(cfg, state, device, dupe_layers=None, dupe_loops=0):
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device=device)
    head_dim = cfg.n_embd // cfg.n_head
    m.cos, m.sin = m._precompute_rotary(m.rotary_seq_len, head_dim, base=10000)
    with torch.no_grad():
        for n, p in m.named_parameters():
            src = state[n]
            if device.type == "cuda" and p.ndim == 2 and p.numel() >= 4096:
                p.data = src.to(device=device, dtype=torch.bfloat16)
            else:
                p.data = src.to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        m.transformer.wte.to(dtype=torch.bfloat16)
        for mod in m.modules():  # SWE-PreTrain: bf16 Linear weights match autocast and fit 3-model causal_check in 80 GiB
            if isinstance(mod, nn.Linear):
                mod.to(dtype=torch.bfloat16)
    if dupe_layers is not None:
        m.set_dupe_layers(int(dupe_layers[0]), int(dupe_layers[1]), int(dupe_loops))
    m.eval()
    return m


def load(ckpt_dir, device):
    device = torch.device(device)
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        meta = json.load(f)
    cfg = GPTConfig(**meta["gpt_config"])
    logit_cap = float(meta.get("logit_cap", LOGIT_CAP))
    ensemble_info = meta.get("logit_avg")

    if ensemble_info and len(ensemble_info) >= 2:
        # SWE-PreTrain: recipe's recency-weighted probability average across late epoch checkpoints
        members = []
        for entry in ensemble_info:
            st = torch.load(os.path.join(ckpt_dir, entry["file"]), map_location="cpu", weights_only=True, mmap=True)
            m = _build_gpt(cfg, st, device, entry.get("dupe_layers"), entry.get("dupe_loops", 0))
            del st
            members.append((m, float(entry["weight"])))
        V = cfg.vocab_size

        def _ensemble_logits(ids):
            B = ids.size(0)
            hs = [m.forward_hidden(ids) for m, _ in members]  # list of [B, T, C]

            def _head_chunk(hc):
                probs = None
                for k, (mk, wk) in enumerate(members):
                    lg = mk.lm_head(hc[:, k])[..., :V].float()
                    if logit_cap > 0:
                        lg = logit_cap * torch.tanh(lg / logit_cap)
                    pk = F.softmax(lg, dim=-1)
                    probs = pk * wk if probs is None else probs.add_(pk, alpha=wk)
                return probs.clamp_min(1e-40).log()

            if B == 1:
                h_stack = torch.stack([h[0] for h in hs], dim=1)  # [T, K, C]
                del hs
                return NC.chunked_logits(h_stack, _head_chunk)[None]
            outs = []
            for b in range(B):
                h_stack = torch.stack([h[b] for h in hs], dim=1)
                outs.append(NC.chunked_logits(h_stack, _head_chunk))
            del hs
            return torch.stack(outs)

        def fn(ids):
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return _ensemble_logits(ids)
            return _ensemble_logits(ids)

        return NC.Model(fn, cfg.sequence_len, ckpt_dir, device, module=nn.ModuleList([m for m, _ in members]))

    state, _ = NC.load_ckpt(ckpt_dir)
    model = _build_gpt(cfg, state, device, meta.get("dupe_layers"), meta.get("dupe_loops", 0))
    del state

    def fn(ids):
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(ids, logit_cap=logit_cap)
        return model(ids, logit_cap=logit_cap)

    return NC.Model(fn, cfg.sequence_len, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = GPTConfig(sequence_len=NC.CONTEXT_32K, vocab_size=NC.VOCAB, n_layer=4, n_head=2, n_kv_head=2, n_embd=64)
    m0 = GPT(cfg)
    m0.init_weights()
    for p in m0.parameters():
        torch.nn.init.normal_(p, std=0.05)
    m1 = GPT(cfg)
    m1.init_weights()
    for p in m1.parameters():
        torch.nn.init.normal_(p, std=0.05)
    os.makedirs(out, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in m0.state_dict().items()}, os.path.join(out, "logit_avg_0.pt"))
    torch.save({k: v.detach().cpu() for k, v in m1.state_dict().items()}, os.path.join(out, "logit_avg_1.pt"))
    meta = dict(
        gpt_config=asdict(cfg),
        logit_cap=LOGIT_CAP,
        dupe_layers=[2, 3],
        dupe_loops=1,
        logit_avg=[
            dict(file="logit_avg_0.pt", weight=1.0 / 3.0, dupe_layers=None, dupe_loops=0),
            dict(file="logit_avg_1.pt", weight=2.0 / 3.0, dupe_layers=[2, 3], dupe_loops=1),
        ],
    )
    NC.save_ckpt(out, m1.state_dict(), meta, tok)
