"""init-06/exp02i-gate-double-softcap: single-factor SwiGLU gate_proj radius x2.0
(sqrt(mlp_gate_softcap) = 2.0 across all 4 ladder sizes).

Mechanism (model.py:544-545, 979-984, 1001-1007; optim_zero1.py:108-113):
  In Inkling2Mini's SwiGLU MLP,
      act = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap),
  with gate_cap = cfg["mlp_gate_softcap"] = 4.0 and up_cap = cfg["mlp_up_softcap"] = 25.0.
  Under ShardedInklingMuonH, ||W_gate||_F and ||W_up||_F are permanently pinned to their
  step-0 norms for all 4,959 steps. Because post_attention_layernorm scales the shared MLP
  input h into BOTH gate_proj and up_proj simultaneously, and post_mlp_scale acts only after
  down_proj, no Adam parameter can alter the pinned gate-to-value radius ratio
  ||W_gate||_F / ||W_up||_F.

  Real 4,959-step 130m GPU runs established that shrinking gainless pinned sigmoid gates
  hurts Dev AgenticBPB (init-08 job 3: gate_proj * 0.40 = 0.172249, +0.00375 worse than
  0.1685 seed-0 reference; init-07 job 3: o_gate_proj * 0.25 = 0.170843, +0.00234 worse).
  At the 1.0x reference init, step-0 std(gate) = 0.99 leaves 95.7% of SwiGLU pre-activations
  inside |gate| < 2.0 (weak sigmoid ON/OFF selectivity) and attenuates RMS(act) to 0.550.
  Scaling gate_proj by sqrt(mlp_gate_softcap) = 2.0 places step-0 std(gate) = 1.98 directly
  at the sigmoid(+-2) switching knees (P(|gate| >= 2) = 31.1%), restores unit step-0
  RMS(act) = 1.066 into down_proj while preserving E[sech^2(gate / 4)] = 0.830 softcap
  gradient transmission, and permanently doubles ||W_gate||_F / ||W_up||_F = 2.0.

Scope & invariants:
  - Paired deterministic rescale of 12/290 tensors at 130m/300m, 24/574 at 520m,
    18/432 at 1_2b (278/290 tensors bit-identical to seed-0 reference at 130m).
  - Zero RNG draws, zero I/O, zero size literals, 0/290 tensor overlap with all
    queued and staged branches across init-01..init-10.
"""
import math
import torch


def init_weights(model, cfg, seed):
    gate_scale = math.sqrt(float(cfg["mlp_gate_softcap"]))  # 2.0 at mlp_gate_softcap = 4.0
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            role = roles[name]
            if role["group"] == "muonh" and role["kind"] == "mlp_gate":
                param.mul_(gate_scale)
