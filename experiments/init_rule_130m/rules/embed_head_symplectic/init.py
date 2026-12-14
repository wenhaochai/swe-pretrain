"""DualSurface-equivariant symplectic initial subspace tying (`embed` <- `0.5 * lm_head @ J`)."""


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    emb = None
    head = None
    for name, param in model.named_parameters():
        kind = roles[name]["kind"]
        if kind == "embed":
            emb = param
        elif kind == "head":
            head = param
    if emb is None or head is None or emb.shape != head.shape:
        raise ValueError("Expected matching embed and head tensors")

    d = int(head.shape[1])
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    for s, t in ((0, s1), (s1, s2), (s2, s3), (s3, d)):
        m = (t - s) // 2
        if m > 0:
            emb[:, s : s + m].copy_(head[:, s + m : s + 2 * m]).mul_(0.5)
            emb[:, s + m : s + 2 * m].copy_(head[:, s : s + m]).mul_(-0.5)
        if t > s + 2 * m:
            emb[:, s + 2 * m : t].copy_(head[:, s + 2 * m : t]).mul_(-0.5)
