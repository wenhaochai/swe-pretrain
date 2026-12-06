"""SWE-PreTrain scoring interface for Slowrun two-hour #4 (anti-phase WD sawtooth + sqrt warmdown, qlabs-eng/slowrun
2ce395d5 two_hour/train.py). Context = 32,768 (32K lock). Scoring uses SDPA causal attention (CPU and CUDA compatible)
and row-chunked softcap head; when >= 2 late epoch checkpoints are saved, evaluates the recipe's recency-weighted
probability average."""
import math
import os
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

import swe_pretrain_common as NC

DEPTH, N_EMBD, N_HEAD = 30, 1792, 14
MAX_SEQ_LEN = NC.CONTEXT_32K
WINDOW_PATTERN = "SSSL"


def print0(s="", **kwargs):
    pass


def _sdpa_attention(q, k, v, window_size, enable_gqa, softmax_scale=None):
    Tq, Tk = q.size(2), k.size(2)
    window = window_size[0]
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa, scale=softmax_scale)
    if Tq == 1:
        if window >= 0 and window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:, :], v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa, scale=softmax_scale)
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa, scale=softmax_scale)


def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), softmax_scale=None):
    # SWE-PreTrain: SDPA causal path for scoring (full 32,768 window under 32K lock, CPU and CUDA compatible)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    return _sdpa_attention(q, k, v, window_size, enable_gqa, softmax_scale=softmax_scale).transpose(1, 2)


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
    use_window_schedule: bool = False


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class Yarn(nn.Module):
    def __init__(self, head_dim, max_seq_len, base=10000):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        inv_freq = self._build_inv_freq(device=torch.device("meta"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos = inv_freq.new_empty(1, max_seq_len, 1, head_dim // 2)
        sin = inv_freq.new_empty(1, max_seq_len, 1, head_dim // 2)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.attn_scale = head_dim ** -0.5

    def _build_inv_freq(self, device):
        return 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))

    @torch.no_grad()
    def reset(self):
        self.inv_freq.copy_(self._build_inv_freq(device=self.inv_freq.device))
        self._refresh_tables()
        self.attn_scale = self.head_dim ** -0.5

    @torch.no_grad()
    def _refresh_tables(self):
        t = torch.arange(self.max_seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        self.cos.copy_(freqs.cos()[None, :, None, :].bfloat16())
        self.sin.copy_(freqs.sin()[None, :, None, :].bfloat16())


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
        return (mix.to(dtype=weight.dtype) @ weight.view(H, d, -1).flatten(1)).view_as(weight)

    def forward(self, x, ve, cos_sin, window_size, softmax_scale=None):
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
        if q.is_cuda and q.dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        elif v.dtype != q.dtype:
            v = v.to(dtype=q.dtype)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size, softmax_scale=softmax_scale)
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

    def forward(self, x, ve, cos_sin, window_size, softmax_scale=None):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, softmax_scale=softmax_scale)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_pattern = config.window_pattern.upper()
        self.short_window = config.sequence_len  # SWE-PreTrain: 32K lock: every window = 32,768
        self.long_window = config.sequence_len
        self.window_sizes = self._compute_window_sizes(self.short_window, self.long_window)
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
        if config.use_window_schedule:
            self.yarn = Yarn(head_dim, self.rotary_seq_len)
        else:
            cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim, base=10000)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        self._dupe_layers = None
        self._dupe_loops = 0

    def set_dupe_layers(self, start, end, loops=2):
        self._dupe_layers = (start, end)
        self._dupe_loops = loops

    def _precompute_rotary(self, seq_len, head_dim, base=10000):
        device = self.transformer.wte.weight.device
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, short_w, long_w):
        char_to_w = {"L": (long_w, 0), "S": (short_w, 0)}
        sizes = [char_to_w[self.window_pattern[i % len(self.window_pattern)]] for i in range(self.config.n_layer)]
        sizes[-1] = (long_w, 0)
        return sizes

    def _get_cos_sin(self, seq_len):
        if hasattr(self, "yarn"):
            return self.yarn.cos[:, :seq_len], self.yarn.sin[:, :seq_len]
        return self.cos[:, :seq_len], self.sin[:, :seq_len]

    def _get_attention_softmax_scale(self):
        if hasattr(self, "yarn"):
            return self.yarn.attn_scale
        return None

    def _run_decoder_layers(self, x, x0, encoder_outputs, start, end, T):
        cos_sin = self._get_cos_sin(T)
        softmax_scale = self._get_attention_softmax_scale()
        for i in range(start, end):
            j = self.config.n_layer - 1 - i
            if 0 <= j < self.encoder_layers:
                x = x + self.skip_weights[i - self.encoder_layers] * encoder_outputs[j]
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i], softmax_scale=softmax_scale)
        return x

    def forward_hidden(self, idx):
        B, T = idx.size()
        x = norm(self.transformer.wte(idx))
        x0 = x
        cos_sin = self._get_cos_sin(T)
        softmax_scale = self._get_attention_softmax_scale()
        encoder_outputs = []
        for i in range(self.encoder_layers):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i], softmax_scale=softmax_scale)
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


def _head_logits(m, h_chunk, vocab_size, logit_cap):
    lg = m.lm_head(h_chunk)[..., :vocab_size].float()
    if logit_cap > 0:
        lg = logit_cap * torch.tanh(lg / logit_cap)
    return lg


def _ensemble_window_logprobs(ids_1b, model, member_states, log_ws, vocab_size, logit_cap, chunk=2048):
    # SWE-PreTrain: single-GPU-model streaming + mmap CPU checkpoints keeps 11-model causal_check < 42 GiB VRAM;
    # every member runs under post-training model._dupe_layers/_dupe_loops, matching orig_train.py evaluate_bpb_logit_avg
    T = ids_1b.size(1)
    out = torch.empty(T, vocab_size, dtype=torch.float32, device=ids_1b.device)
    params = dict(model.named_parameters())
    for k, (sd, log_w) in enumerate(zip(member_states, log_ws)):
        for n, p in params.items():
            p.copy_(sd[n], non_blocking=True)
        h = model.forward_hidden(ids_1b)[0]
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            lp = F.log_softmax(_head_logits(model, h[s:e], vocab_size, logit_cap), dim=-1) + log_w
            if k == 0:
                out[s:e] = lp
            else:
                out[s:e] = torch.logaddexp(out[s:e], lp)
        del h
    return out


def _build_gpt(cfg, state, device, dupe_layers, dupe_loops, bf16_weights=False):
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device=device)
    if cfg.use_window_schedule:
        m.yarn.reset()
    else:
        head_dim = cfg.n_embd // cfg.n_head
        m.cos, m.sin = m._precompute_rotary(m.rotary_seq_len, head_dim, base=10000)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(state[n])
    if device.type == "cuda":
        m.transformer.wte.to(dtype=torch.bfloat16)
        if bf16_weights:  # SWE-PreTrain: keep 11-checkpoint ensemble weights in bf16 (matching autocast) to fit 80 GiB H100
            for mod in m.modules():
                if isinstance(mod, nn.Linear):
                    mod.to(dtype=torch.bfloat16)
    if dupe_layers is not None:
        m.set_dupe_layers(dupe_layers[0], dupe_layers[1], loops=dupe_loops)
    m.eval()
    return m


def load(ckpt_dir, device):
    device = torch.device(device)
    state, meta = NC.load_ckpt(ckpt_dir)
    cfg = GPTConfig(**meta["gpt_config"])
    logit_cap = float(meta.get("logit_cap", 10.0))
    ens_entries = meta.get("logit_avg") or []
    valid_ens = [e for e in ens_entries if os.path.isfile(os.path.join(ckpt_dir, e["file"]))]

    if len(valid_ens) >= 2:
        del state
        member_states = []
        weights = []
        for e in valid_ens:
            sd = torch.load(os.path.join(ckpt_dir, e["file"]), map_location="cpu", weights_only=True, mmap=True)
            member_states.append(sd)
            weights.append(float(e["weight"]))
        # SWE-PreTrain: orig_train.py evaluates all ensemble checkpoints on post-training orig_model (final dupe_layers/loops)
        model = _build_gpt(cfg, member_states[-1], device, meta.get("dupe_layers"), int(meta.get("dupe_loops", 0)),
                           bf16_weights=(device.type == "cuda"))
        w_sum = sum(weights)
        log_ws = [math.log(w / w_sum) for w in weights]

        def fn(ids):
            B = ids.size(0)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rows = [_ensemble_window_logprobs(ids[b:b + 1], model, member_states, log_ws, cfg.vocab_size, logit_cap)
                            for b in range(B)]
            else:
                rows = [_ensemble_window_logprobs(ids[b:b + 1], model, member_states, log_ws, cfg.vocab_size, logit_cap)
                        for b in range(B)]
            return rows[0][None] if B == 1 else torch.stack(rows)

        return NC.Model(fn, NC.CONTEXT_32K, ckpt_dir, device, module=model)

    model = _build_gpt(cfg, state, device, meta.get("dupe_layers"), int(meta.get("dupe_loops", 0)))
    del state

    def fn(ids):
        B = ids.size(0)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(ids)
                rows = [NC.chunked_logits(h[b], lambda t: _head_logits(model, t, cfg.vocab_size, logit_cap))
                        for b in range(B)]
        else:
            h = model.forward_hidden(ids)
            rows = [NC.chunked_logits(h[b], lambda t: _head_logits(model, t, cfg.vocab_size, logit_cap))
                    for b in range(B)]
        return rows[0][None] if B == 1 else torch.stack(rows)

    return NC.Model(fn, NC.CONTEXT_32K, ckpt_dir, device, module=model)


def _cpu_check_tiny(out, tok):
    cfg = GPTConfig(sequence_len=NC.CONTEXT_32K, vocab_size=NC.VOCAB, n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
                    use_iha=True, iha_mix_v=True, use_window_schedule=False)
    os.makedirs(out, exist_ok=True)
    models = []
    for _ in range(2):
        with torch.device("meta"):
            m = GPT(cfg)
        m.to_empty(device="cpu")
        m.cos, m.sin = m._precompute_rotary(m.rotary_seq_len, cfg.n_embd // cfg.n_head, base=10000)
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)
        models.append(m)
    torch.save({k: v.detach().float().cpu() for k, v in models[0].state_dict().items()}, os.path.join(out, "logit_avg_0.pt"))
    torch.save({k: v.detach().float().cpu() for k, v in models[1].state_dict().items()}, os.path.join(out, "logit_avg_1.pt"))
    meta = dict(
        gpt_config=asdict(cfg),
        logit_cap=10.0,
        dupe_layers=[1, 2],
        dupe_loops=1,
        logit_avg=[
            dict(file="logit_avg_0.pt", weight=1.0 / 3.0, dupe_layers=[1, 2], dupe_loops=1),
            dict(file="logit_avg_1.pt", weight=2.0 / 3.0, dupe_layers=[1, 2], dupe_loops=1),
        ],
    )
    NC.save_ckpt(out, models[1].state_dict(), meta, tok)
