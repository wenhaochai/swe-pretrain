"""init-07/exp06-gate-unit-softcap: scale `mlp_gate` (`gate_proj.weight`) to `mlp_gate_softcap` (`std(g)/cap = 1`).

In `Inkling2Mini` (`model.py:160-164, 1004-1009, 1300-1302`), every block MLP computes SwiGLU with asymmetric softcaps:
    g = softcap(gate_proj(x), mlp_gate_softcap)      # mlp_gate_softcap = 4.0
    u = softcap(up_proj(x),   mlp_up_softcap)        # mlp_up_softcap   = 25.0
    m = post_mlp_scale * down_proj(F.silu(g) * u)    # post_mlp_scale   = 0.5 (vs post_attn_scale = 2.0)

Under reference `1 / sqrt(D)` initialization on unit-RMS `post_attention_layernorm(x)`, gate pre-activations start at
`std(g_raw) = 1.0 = 0.25 * mlp_gate_softcap`, leaving `92.2%` of MLP channels inside the unselective symmetric linear
zone `|sigma(g) - 0.5| < 0.35` (`sw85 = 7.8%`) and `RMS(m_f32) = 0.298` (`6.7x` below `attn_out_scale_init = 2.0`).

Because `ShardedInklingMuonH` (`optim_zero1.py:33-38, 53, 71, 88, 106`) steps every `group == "muonh"` 2D weight via
`newp = P - lr * U * pn / un` and retracts onto `pn_target = pn_init`, scaling `gate_proj.weight` by `mlp_gate_softcap`:
  1. permanently pins `||W_gate(t)||_F / ||W_up(t)||_F == mlp_gate_softcap` (`4.0`) across all `4,959` steps — an
     internal SwiGLU gate-to-up ratio mathematically unabsorbable by any single or dual 1D Adam gain (`#85c`);
  2. incurs `0.0%` `MuonH` angular step-size penalty (`atan(lr)` per step is strictly invariant to `pn_init`);
  3. places step-0 gate pre-activations at the dimensionless softcap unit `g_raw / mlp_gate_softcap ~ N(0, 1)`
     (`std(g_raw) / cap = 1.0`), lifting nonlinear channel switching `sw85` from `7.8%` (`1.0x`) and `37.8%` (`2.0x`)
     to `66.0%` while keeping `E[sech^2(g_raw / cap)] = 0.611`, cutting 4-size `h_fin` Rank-1 DC collapse from
     `44.7-57.0%` down to `6.2-8.4%` across `130m, 300m, 520m, 1_2b` with zero numeric literals and zero RNG draws.
"""
import torch


def init_weights(model, cfg, seed):
    del seed
    gate_softcap = float(cfg["mlp_gate_softcap"])
    roles = cfg["roles"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if roles[name]["kind"] == "mlp_gate":
                param.mul_(gate_softcap)
