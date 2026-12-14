"""init-08/exp01-gate-softcap-ratio: pure single-factor `gate_proj.weight` softcap-ratio scaling.

In `_mlp_and_sconv`, `gate_proj` and `up_proj` share a single Adam RMSNorm gain (`post_attention_layernorm`),
while NorMuonH (`muon_wd = 0`) permanently pins both `||W_gate||_F` and `||W_up||_F` to their initial radii.
Thus the ratio `||W_gate||_F / ||W_up||_F` cannot be absorbed by any Adam gain during training.
Reference initialization sets `||W_gate||_F == ||W_up||_F = sqrt(inter)`, even though `gate` enters the tight
asymmetric gate `softcap(g, mlp_gate_softcap=4.0) * sigmoid(g)` while `up` enters the linear-regime softcap
`softcap(u, mlp_up_softcap=25.0)`.

Scaling `gate_proj.weight` (`role["kind"] == "mlp_gate"`) in place by
`sqrt(cfg["mlp_gate_softcap"] / cfg["mlp_up_softcap"])` (= 0.40) keeps all 290 initial random directions
paired with the reference draw (`seed`) and leaves all other 278/290 tensors bit-identical.
"""
import math


def init_weights(model, cfg, seed):
    roles = cfg["roles"]
    gate_scale = math.sqrt(float(cfg["mlp_gate_softcap"]) / float(cfg["mlp_up_softcap"]))
    for name, param in model.named_parameters():
        if roles[name]["kind"] == "mlp_gate":
            param.mul_(gate_scale)
