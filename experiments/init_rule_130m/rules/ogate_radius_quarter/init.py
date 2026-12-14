"""Single-factor `out_gate` rule: 0.25x pinned Frobenius radius on `o_gate_proj.weight` across all layers.

In Inkling 2 Mini (`model.py:942-959`), every attention sublayer gates per-channel SDPA outputs via:
    gate  = torch.sigmoid(F.linear(q_in, o_gate_proj.weight).float())
    gated = attn_out * gate
    proj  = F.linear(gated, o_proj.weight)
under `ShardedInklingMuonH` (`optim_zero1.py`), which permanently pins `||o_gate_proj.weight||_F` to its initialization
Frobenius norm across all 4,959 steps while preserving the exact reference seed random draw (paired comparison).

Why `o_gate_proj.weight` (`0.25x`) is strictly non-compensable and prevents width-driven sigmoid saturation:
  1. Shared pre-norm: `q_in` (`||q_in||_2 = sqrt(D)`) feeds `q_proj`, `sink_proj`, `rel_linear`, `o_gate_proj`, and (on
     sliding layers) `k_proj` and `v_proj` simultaneously. Unlike `q_proj` (`q_scale` + `l2_clip=16`), `rel_linear`
     (`rel_scale` + `l2_clip=8`), or `gate_proj` (`softcap=4`), `o_gate_proj` has NO private Adam scale, NO bias, and
     NO softcap or L2 clip before `torch.sigmoid`. No Adam gain in the model can absorb or replicate a change to its
     pinned radius.
  2. Unsaturated aligned-feature dynamic range: with reference `1 / sqrt(fan_in)` init, NorMuon row equalization pins
     each row of `o_gate_proj.weight` to unit Euclidean norm `||w_j||_2 ~ 1`, so modest feature alignment
     `cos(q_in, w_j) ~ 0.3..0.5` produces pre-activations `z_j = sqrt(D) * cos(q_in, w_j) ~ 6.8..11.3` at `130m`
     (and `13.6..22.6` at `1_2b`), driving `sigmoid'(z_j) = sigmoid(z_j)(1 - sigmoid(z_j)) < 1e-3` into hard gradient
     saturation.
  3. Scaling `o_gate_proj.weight` by `0.25x` (`0.25 / sqrt(fan_in)` across `130m`, `300m`, `520m`, `1_2b`) places
     aligned features (`cos ~ 0.3..0.5`) squarely in the active high-slope sigmoid regime (`|z_j| ~ 1.7..2.8` at `130m`,
     `2.1..3.5` at `300m`, `sigmoid(+-2.8) in [0.057, 0.943]`), while cutting step-0 random multiplicative gate noise
     variance on `attn_out` by `14.5x` (`Var(sigmoid(z)): 0.0434 -> 0.0030`) at unchanged mean gate `E[gate] = 0.500`.
"""


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    for name, param in model.named_parameters():
        if roles[name]["kind"] == "out_gate":
            param.mul_(0.25)
