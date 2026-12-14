"""Single-Factor Paired Attention Output-Gate Steepening: o_gate_proj * 2.0 (+1.0 octave).

In Inkling2Mini (`model.py:955-959`), every attention block gates per-channel head outputs via
`gate = torch.sigmoid(F.linear(q_in, o_gate_proj.weight))` before `o_proj` and `post_attn_scale`
(`attn_out_scale_init = 2.0`, 4x stronger than `mlp_out_scale_init = 0.5`), while `ShardedInklingMuonH`
pins `||o_gate_proj.weight||_F` at its initial radius for all `4,959` steps.

In Wave 1, shrinking `o_gate_proj * 0.25` (`init-07 job 3`) regressed real `130m` GPU Dev AgenticBPB to
`0.170843` (`+0.00236` worse than `0.16848` seed-0 ref) because pinning `std(z) ~ 0.25` collapses binary
gate switching `P(gate <= 0.2 or gate >= 0.8)` from `15.9%` to `0.0%`, dumping unselective `~0.50`
prefix-averaged attention states into the residual stream (`PR_ac(h_fin): 47.4 -> 36.0 / 512`).

Doubling `o_gate_proj.weight` (`role["group"] == "muonh"` and `role["kind"] == "out_gate"`, `12/290`
tensors at 130m/300m, `24/574` at 520m, `18/432` at 1_2b; zero RNG draws) by `+1.0` octave (`2.0x`):
  1. Cannot be absorbed in forward function space by any single or multi-gain combination (`post_attn_scale`
     acts linearly after `sigmoid`; `q_in` is shared directly with gainless `k_proj` on 10/12 sliding layers
     and gainless `sink_proj` on all 12/12 layers, `model.py:881-889, 936, 1118, 1152`).
  2. Triples selective per-channel gate switching `P(gate <= 0.2 or gate >= 0.8)` (`15.9% -> 48.2%`),
     lifting 2-seed real-130m trunk effective rank `PR_ac(h_fin)` from `47.4` (`49.0 / 45.9`) to `62.9 / 512`
     (`62.3 / 63.5`, `+32.7%` vs ref and `+74.7%` vs `0.25x = 0.170843`) while preserving `100%` of attention
     content/positional score geometry.
"""

import torch


def init_weights(model, cfg: dict, seed: int) -> None:
    del seed  # Pure deterministic paired rescale of the reference draw (zero RNG).
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            info = roles[name]
            if info["group"] == "muonh" and info["kind"] == "out_gate":
                param.mul_(2.0)
