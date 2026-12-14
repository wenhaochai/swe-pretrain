"""Attenuate only the output-projection mode shared by GQA siblings."""


def init_weights(model, cfg, seed):
    kv = cfg['kv_heads']
    siblings = cfg['heads'] // kv
    if siblings == 1:
        return
    for name, weight in model.named_parameters():
        if cfg['roles'][name]['kind'] != 'attn_out':
            continue
        # Keys/values are repeated in contiguous groups of query heads.
        heads = weight.double().reshape(weight.shape[0], kv, siblings, cfg['head_dim'])
        contrast = heads - 0.5 * heads.mean(dim=2, keepdim=True)
        contrast.mul_(heads.norm() / contrast.norm().clamp_min(1e-12))
        weight.copy_(contrast.reshape_as(weight))
