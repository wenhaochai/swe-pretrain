"""Per-token bits of a model M on one token sequence, evaluated with sliding windows.

Windows. L = window tokens of the text = min(M.context, SWE_PRETRAIN_MAX_WINDOW) - (1 if M.bos_id is not None else 0);
stride S = L // 2. Window k covers ids[k*S : k*S + L]; window 0 scores all its tokens, window k >= 1 scores only the
tokens no earlier window scored (its last S tokens), so every token is scored once with at least L - S tokens of
context (all earlier tokens in window 0). Each window gets M.bos_id in front, except window 0 when the text itself
starts with bos_id (the chat rendering starts with <|begin_of_text|>): then ids[0] is context only and gets no
bits (NaN). Windows run one at a time (batch 1), in order.

Bits. The harness takes log_softmax of the model's logits itself (float32, in chunks of positions):
bits_i = (logsumexp(logits[pos]) - logits[pos, ids[i]]) / ln 2, pos = the position that predicts ids[i].
"""
import math
import os

import numpy as np
import torch

LN2 = math.log(2.0)
MAX_WINDOW = int(os.environ.get("SWE_PRETRAIN_MAX_WINDOW", "65536"))
CHUNK = 2048


def window_len(M):
    ctx = min(int(M.context), MAX_WINDOW)
    L = ctx - (1 if M.bos_id is not None else 0)
    if L < 2:
        raise ValueError(f"M.context={M.context} is too small")
    return L


def plan(n, L, bos_id, first_id):
    """[(lo, hi, s, prepend)]: window ids[lo:hi], tokens ids[s:hi] scored, prepend = BOS in front."""
    S = max(1, L // 2)
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = bos_id is not None and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _bits_of(logits, targets):
    """logits [T, V] (any float dtype), targets [T] -> bits [T] float64 numpy."""
    out = []
    for a in range(0, logits.shape[0], CHUNK):
        lg = logits[a:a + CHUNK].float()
        if not torch.isfinite(lg).all():
            raise FloatingPointError("non-finite logits")
        lse = torch.logsumexp(lg, dim=-1)
        tl = lg.gather(1, targets[a:a + CHUNK, None])[:, 0]
        out.append(((lse - tl) / LN2).double().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


@torch.no_grad()
def token_bits(M, ids, device):
    """bits per token of ids (float64 numpy, NaN = no prediction); one M.logits call per window."""
    n = len(ids)
    bits = np.full(n, np.nan)
    if n == 0:
        return bits
    L = window_len(M)
    t = torch.as_tensor(ids, dtype=torch.long)
    for lo, hi, s, prepend in plan(n, L, M.bos_id, int(ids[0])):
        seg = t[lo:hi]
        off = 1 if prepend else 0
        x = torch.cat([torch.tensor([M.bos_id], dtype=torch.long), seg]) if prepend else seg
        logits = M.logits(x[None].to(device))
        if logits.dim() != 3 or logits.shape[0] != 1 or logits.shape[1] != x.numel():
            raise ValueError(f"M.logits returned shape {tuple(logits.shape)} for input {tuple(x[None].shape)}")
        s_eff = max(s, lo + 1 - off)            # the first token of an un-prefixed window 0 has no prediction
        if s_eff >= hi:
            continue
        pos = torch.arange(s_eff - lo + off - 1, hi - lo + off - 1, device=logits.device)
        tgt = t[s_eff:hi].to(logits.device)
        bits[s_eff:hi] = _bits_of(logits[0].index_select(0, pos), tgt)
        del logits
    return bits


@torch.no_grad()
def causal_check(M, ids, device, n_pos=4, tol=1e-3, seed=0):
    """Change the tokens after a position p; the logits at p and before must stay within tol. Checks a full window
    and a shorter one. Returns {ok, max_diff, checks}."""
    g = torch.Generator().manual_seed(seed)
    L = window_len(M)
    t = torch.as_tensor(ids, dtype=torch.long)
    pool = t.clone()
    checks, worst = [], 0.0
    for T in sorted({min(L, len(t)), max(4, min(L, len(t)) // 2 + 1)}, reverse=True):
        if T > len(t) or T < 4:
            continue
        lo = int(torch.randint(0, len(t) - T + 1, (1,), generator=g))
        seg = t[lo:lo + T]
        x = torch.cat([torch.tensor([M.bos_id]), seg]) if M.bos_id is not None else seg
        base = M.logits(x[None].to(device))[0]
        for _ in range(n_pos):
            p = int(torch.randint(0, x.numel() - 1, (1,), generator=g))
            x2 = x.clone()
            k = x.numel() - p - 1
            x2[p + 1:] = pool[torch.randint(0, len(pool), (k,), generator=g)]
            if bool((x2[p + 1:] == x[p + 1:]).all()):   # rare (e.g. a one-token pool); force a change
                other = pool[pool != x[p + 1]]
                x2[p + 1] = other[0] if len(other) else (x[p + 1] + 1)
            out = M.logits(x2[None].to(device))[0]
            d = 0.0
            for a in range(0, p + 1, CHUNK):
                b = min(p + 1, a + CHUNK)
                d = max(d, float((out[a:b].float() - base[a:b].float()).abs().max()))
            worst = max(worst, d)
            checks.append({"T": int(x.numel()), "p": p, "max_diff": d})
            del out
        del base
    return {"ok": bool(checks) and worst <= tol, "max_diff": worst, "tol": tol, "checks": checks}
