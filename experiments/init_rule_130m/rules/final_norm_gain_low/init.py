"""Line 6 (Token geometry): width-scaled step-0 readout gain on model.norm.

Sets the final RMSNorm gain vector `model.norm` (`wd = 0.0`, free Adam) to the
zero-constant muP width law `ln(V) / sqrt(D)` (`kexue.fm/archives/11647`),
pinning the step-0 Cauchy-Schwarz aligned logit ceiling `gamma_0(D) * sqrt(D) == ln(V)`
across all model widths while scaling step-0 random logit std as `Theta(1 / sqrt(D))`
and preserving `1.000000x` Frobenius norm on `embed.weight`, `lm_head.weight`,
and every 2D trunk matrix (`0` permanent `AdamH` sphere loss, `0` `mtp.out_ln` strain).
"""
import math


def init_weights(model, cfg, seed):
    gamma_0 = math.log(float(cfg["vocab"])) / math.sqrt(float(cfg["hidden"]))
    model.norm.data.fill_(gamma_0)
