"""A tiny byte-level causal transformer implementing the SWE-PreTrain model interface (tests only).

load(ckpt_dir, device) reads <ckpt_dir>/tiny.json: {"context": int, "causal": bool, "seed": int, "kind": "transformer" |
"uniform" | "bigram", "broken_roundtrip": bool}. Weights are random (seeded) unless <ckpt_dir>/tiny.pt exists;
"uniform" returns zero logits; "bigram" predicts next = (prev + 1) % 256 with probability P_RIGHT and spreads the rest
evenly.
"""
import json
import math
import os

import torch
import torch.nn as nn

V = 257          # 256 bytes + BOS
BOS = 256
P_RIGHT = 0.5


class Tiny(nn.Module):
    def __init__(self, context, causal, d=32, layers=2, heads=2):
        super().__init__()
        self.context, self.causal, self.heads = context, causal, heads
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(context, d)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True)
                                    for _ in range(layers))
        self.head = nn.Linear(d, V)

    def forward(self, ids):
        T = ids.shape[1]
        h = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=ids.device) if self.causal else None
        for b in self.blocks:
            h = b(h, src_mask=mask, is_causal=self.causal)
        return self.head(h)


class M:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.context = int(cfg.get("context", 64))
        self.bos_id = BOS
        self.kind = cfg.get("kind", "transformer")
        self.device = device
        torch.manual_seed(int(cfg.get("seed", 0)))
        self.net = Tiny(self.context, bool(cfg.get("causal", True))).to(device).eval()
        if os.path.exists(cfg.get("_weights", "")):
            self.net.load_state_dict(torch.load(cfg["_weights"], map_location=device, weights_only=True))

    def tokenize(self, text):
        return list(text.encode("utf-8"))

    def detokenize(self, ids):
        s = bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", errors="replace")
        return s[:-1] if self.cfg.get("broken_roundtrip") and s else s

    @torch.no_grad()
    def logits(self, ids):
        assert ids.shape[1] <= self.context, (ids.shape, self.context)
        if self.kind == "uniform":
            return torch.zeros(ids.shape[0], ids.shape[1], V, device=ids.device)
        if self.kind == "bigram":
            nxt = (ids + 1) % 256
            out = torch.full((ids.shape[0], ids.shape[1], V), math.log((1 - P_RIGHT) / (V - 1)), device=ids.device)
            out.scatter_(2, nxt[..., None], math.log(P_RIGHT))
            return out
        return self.net(ids)


def load(ckpt_dir, device):
    p = os.path.join(ckpt_dir, "tiny.json")
    if os.path.exists(p):
        with open(p) as f:
            cfg = json.load(f)
    else:
        cfg = {}
    cfg["_weights"] = os.path.join(ckpt_dir, "tiny.pt")
    return M(cfg, device)
