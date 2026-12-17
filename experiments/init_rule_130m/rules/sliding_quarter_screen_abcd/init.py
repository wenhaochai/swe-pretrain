"""SAP with five binary factors; the three unused columns estimate noise."""
import math

ACTIVE = 'ABCD'


def init_weights(model, cfg, seed):
    width = cfg['hidden']
    if 'E' in ACTIVE:
        # Retain private and stem coordinates; attenuate prefix/suffix sharing.
        cut = 3 * width // 4
        model.embed_norm[:cut].fill_(math.sqrt((width - (width - cut) / 16) / cut))
        model.embed_norm[cut:].fill_(0.25)
    for block in model.layers:
        if block.is_sliding:
            block.post_attn_scale.fill_(cfg['mlp_out_scale_init'])
            continue
        if 'A' in ACTIVE:
            block.rel_scale.mul_(0.5)
        if 'B' in ACTIVE:
            cut = width // 2
            block.v_input_layernorm[:cut].fill_(math.sqrt((width - (width - cut) / 4) / cut))
            block.v_input_layernorm[cut:].fill_(0.5)
        if 'C' in ACTIVE:
            block.k_sconv_static[0].fill_(1.5)
        if 'D' in ACTIVE:
            # Double the direct coefficient (implicit skip + learned tap).
            block.post_attn_sconv[0].mul_(2.0).add_(1.0)
