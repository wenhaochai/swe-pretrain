# Init rules at 130m

This branch holds the code behind the run record of the experiment page
[Init Rules for SWE-PreTrain](https://wenhaochai.com/exps/swe-pretrain-init.html).
Each run changes only the weight-init rule of one frozen trainer.
The model, the optimizer, the data, the data order, the step count and the scorer are the same in every run.

## Contents

| Path | What it is |
|---|---|
| `ink/` | The frozen trainer: Inkling 2 Mini (`ink/code/model.py`), MuonH and AdamH (`ink/optim_zero1.py`), the training loop (`ink/train_ot_ink.py`) and its attention and short-convolution kernels (`ink/code/`). |
| `ink/FROZEN.json` | The sha256 of each trainer file as it ran (tree sha256 `6be88996f002757959d3362dabb43f721afde05ad594384e55b162a98edef81f`). |
| `nanotb/init_gen.py`, `nanotb/init_common.py` | Builds the model on CPU, runs the reference init, then calls the rule's `init_weights(model, cfg, seed)` and saves the state_dict. |
| `rules/<rule>/init.py` | The rules of the record, identical to the submitted files except for trimmed comments and docstrings. |

The trainer files differ from the files that ran only in comments, docstrings and two default data paths.
Their Python syntax trees are identical once docstrings and those two path constants are set aside.
The sha256 values in `FROZEN.json` therefore describe the files as they ran, not these copies.

## Rules

In many rule files, internal names and numbers were trimmed from comments and docstrings after scoring. The code is unchanged: the syntax trees without docstrings are identical to the submitted files. The table gives the sha256 of each file as published.

| Rule | Path | init.py sha256 | Init seed | Dev AgenticBPB |
|---|---|---|---:|---:|
| Reference rule | `rules/reference` | `108005e1de7a…` | 0 | 0.16913 |
| `k_proj` radius ×2.2 (sliding) and ×1.36 (full) | `rules/kproj_radius_x2.2` | `4cdc69e2f3ce…` | 0 | 0.17402 |
| `k_proj` radius at the L2 clip | `rules/kproj_radius_clip` | `f2e0b54ad32f…` | 0 | 0.16724 |
| Embedding std 0.5/√D | `rules/embed_std_half` | `724d0e41ab62…` | 0 | 0.16318 |
| `o_gate_proj` radius ×0.25 | `rules/ogate_radius_quarter` | `6db6a3742620…` | 0 | 0.17084 |
| `gate_proj` radius ×0.40 | `rules/gateproj_radius_x0.40` | `9769466ad7ca…` | 0 | 0.17225 |
| `o_proj` and `down_proj` ×1/√(1+pos) within each residual block | `rules/intrablock_resid_decay` | `9da4a9238254…` | 0 | 0.16673 |
| Damped symmetric polar orthogonalization of every trunk matrix, per GQA group, norm kept | `rules/gqa_polar_damped` | `93953aac590a…` | 0 | 0.17050 |
| `k_proj` radius ×0.5 on sliding-window layers only | `rules/kproj_sliding_half` | `4af3f1b7c838…` | 0 | 0.17416 |
| `rel_proj` radius ×0.5 (the positional-bias table) | `rules/reltable_radius_half` | `f8b2a84fdaaa…` | 0 | 0.16775 |
| `sink_proj` radius ×√((H+KV)/(2·KV)) on full-attention layers | `rules/sink_full_gqa_scale` | `a1dd902fedeb…` | 0 | 0.16805 |
| Embedding std 0.5/√D, the reference draw rescaled | `rules/embed_rescale_half` | `299d384a755a…` | 0 | 0.16392 |
| `k_sconv_proj` and `v_sconv_proj` radius ×`sconv_init_std` on full-attention layers | `rules/dyn_sconv_std` | `4cfbb8092fe1…` | 0 | 0.16498 |
| `k_sconv_proj` and `v_sconv_proj` radius ×`sconv_init_std` on full-attention layers | `rules/dyn_sconv_std` | `4cfbb8092fe1…` | 1 | 0.16632 |
| `rel_proj` on a smooth log-distance basis, radius kept | `rules/rel_smooth_basis` | `0cbe41970d03…` | 0 | 0.16611 |
| Embedding std 0.5/√D (reference draw) plus a causal K-gram key shingle | `rules/embres_kshingle` | `84d093bf50fe…` | 0 | 0.16770 |
| `rel_linear` radius ×1/√d_rel (the positional query) | `rules/rel_query_inv_sqrt_drel` | `4d7bc7516d53…` | 0 | 0.16734 |
| Polar conditioning of every attention MuonH matrix (radii kept) | `rules/attn_polar_condition` | `c22c4172932f…` | 0 | 0.16946 |
| `post_mlp_sconv` taps: causal 4-gram rotation by π/4 | `rules/post_mlp_sconv_rot45` | `3c2ce8752579…` | 0 | 0.16832 |
| `gate_proj` radius ×2 (√ of the gate softcap) | `rules/gateproj_radius_x2` | `7b11c4cddb29…` | 0 | 0.16591 |
| Embedding = 0.5 × a symplectic copy of `lm_head`, per slice | `rules/embed_head_symplectic` | `46a85bf408e6…` | 0 | 0.16810 |
| One query head per KV group blended 45° toward its key (norms kept) | `rules/qk_selfmatch_one_head` | `93c4148924e7…` | 0 | 0.16424 |
| Embedding private slice ×√(D/2), shared slices kept | `rules/embed_private_slice_scale` | `e06c5203a4ec…` | 0 | 0.16605 |
| Attention output-gate projection ×2 | `rules/ogate_radius_x2` | `ae89fd81a1a1…` | 0 | 0.17485 |
| Embedding ×√D (std 1/√D), reference draw kept | `rules/embed_scale_sqrtD` | `8a23f7b50c0d…` | 0 | 0.16973 |
| `dyn_sconv_std` plus full-attention `k_proj` ×√((2K+1)/(K+1)) | `rules/dyn_sconv_std_kproj_parity` | `3bbd9dd5d158…` | 0 | 0.16453 |
| Full-attention `o_proj`: half the heads per KV group blended 45° toward `v_proj` (norms kept) | `rules/ov_copy_full_attn` | `1e1d8954be7a…` | 0 | 0.16474 |
| MLP `down_proj` columns blended toward `up_proj`ᵀ, weight √(D/inter) (norms kept) | `rules/mlp_down_up_copy` | `c520db6b3073…` | 0 | 0.17092 |
| `post_mlp_scale` = `attn_out_scale_init` (0.5 → 2.0) | `rules/post_mlp_scale_parity` | `c18e7f7609d3…` | 0 | 0.16293 |
| Embedding ×0.5√D plus the q-k self-match | `rules/combo_embed_qk_selfmatch` | `02460e5b9244…` | 0 | 0.16475 |
| `lm_head` per DualSurface slice: tight frame with equal row norms (norms kept) | `rules/head_slice_tight_frame` | `c5c43c63e0ef…` | 0 | 0.16587 |
| Embedding ×0.5√D plus `dyn_sconv_std` | `rules/combo_embed_dyn_sconv_std` | `095b26514338…` | 0 | 0.16544 |
| `o_proj`: the mean over GQA sibling heads halved (norm kept) | `rules/oproj_sibling_mean_half` | `717b25c2cab7…` | 0 | 0.16502 |
| `post_mlp_scale_parity` plus `dyn_sconv_std` | `rules/combo_postmlp_dyn_sconv` | `3e1b1d2abb68…` | 0 | 0.16532 |
| `post_mlp_scale` = √(attn_out_scale_init · mlp_out_scale_init) (0.5 → 1.0) | `rules/post_mlp_scale_half` | `6b5c99ee6998…` | 0 | 0.16429 |
| `down_proj` × attn_out_scale_init / mlp_out_scale_init (×4; same function as post_mlp parity) | `rules/down_proj_parity` | `c1a46b358e42…` | 0 | 0.16361 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 0 | 0.16320 |
| `post_mlp_scale_parity` plus `qk_selfmatch_one_head` (two files) | `rules/m01_pms_qk` | `164746c8eaa0…` | 0 | 0.16400 |
| full-attention K/V static short-conv taps: lag 0 = 1 | `rules/full_kv_static_lag0` | `78ffbaa1968c…` | 0 | 0.17210 |
| `post_attention_layernorm` × √(attn_out_scale_init / mlp_out_scale_init) (×2) | `rules/paln_quad_parity` | `a12ca72cf961…` | 0 | 0.16422 |
| sliding-layer `post_mlp_sconv`: DC-null white-noise filter | `rules/sliding_post_mlp_sconv_dcnull` | `985b74f91063…` | 0 | 0.16851 |
| `gate_proj` scaled so std(gate) = mlp_gate_softcap | `rules/gate_unit_softcap` | `31d662930172…` | 0 | 0.16625 |
| sliding-layer `o_proj`: GQA sibling heads set to +Vᵀ and −Vᵀ (norm kept) | `rules/sliding_ov_dipole` | `e74dc9472db1…` | 0 | 0.16652 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.16782 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.16501 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.17225 |
| Reference rule (same file as above), init seed 1 | `rules/reference` | `108005e1de7a…` | 1 | 0.17554 |
| Embedding rule (`embed_std_half`), init seed 1 | `rules/embed_std_half` | `724d0e41ab62…` | 1 | 0.16819 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), rerun | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 0 | 0.16346 |
| Reference (same file as above), init seed 1 | `rules/reference` | `108005e1de7a…` | 1 | 0.17598 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 1 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 1 | 0.16305 |
| Reference (same file as above), init seed 2 | `rules/reference` | `108005e1de7a…` | 2 | 0.16956 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 2 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 2 | 0.16352 |
| Reference (same file as above), init seed 3 | `rules/reference` | `108005e1de7a…` | 3 | 0.16877 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 3 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 3 | 0.16249 |

From 2026-12-14 the rules are scored at 300m (reference 0.14597, mean of 3 runs at init seed 0):

| Rule | Directory | init.py sha256 | Init seed | 300m Dev AgenticBPB |
| --- | --- | --- | --- | --- |
| `o_gate_proj`: GQA heads blended −45° toward −`v_proj` (norm kept) | `rules/ogate_v_antiecho` | `5612c23bc589…` | 0 | 0.14556 |
| `v_proj` of the sliding layer before each full-attention layer: half the KV groups blended +45° for a q-k / o-v induction pair (norm kept) | `rules/vproj_olsson_halfkv` | `06bbd41c1d33…` | 0 | 0.14363 |
| `up_proj`: each row made orthogonal to its gate row, row norms kept, signs balanced across rows | `rules/up_gate_signbal` | `ed5fefda9976…` | 0 | 0.14359 |
| sliding-layer `v_proj` blended −45° toward −`o_proj`ᵀ (norm kept) | `rules/sliding_v_neg_ov` | `6c816e1642e0…` | 0 | 0.14818 |
| MLP `down_proj` tilted toward the next layer's key subspace (norm kept) | `rules/down_next_k_subspace` | `6b9e0e37db6d…` | 0 | 0.14414 |
| `q_scale`: the first query head of each KV group set to a higher starting temperature | `rules/qscale_anchor_temp` | `64d97e02f725…` | 0 | 0.15287 |
| Full-attention `o_proj`: half the heads per KV group blended 45° toward `v_proj` (same file as above) | `rules/ov_copy_full_attn` | `1e1d8954be7a…` | 0 | 0.15042 |
| One query head per KV group blended 45° toward its key (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/qk_selfmatch_one_head` | `93c4148924e7…` | 1 | 0.14272 |
| Full-attention `k_proj`: half the KV groups blended +45° toward a two-layer key-composition target from the preceding sliding block (norm kept) | `rules/kproj_olsson_kcomp_full` | `cb0d98e1ba88…` | 0 | 0.15052 |
| `q_proj`: sibling query head r = 1 of each KV group matched to the token-private half of its key (norm kept) | `rules/qproj_r1_private_qk` | `1308fd2bba7b…` | 0 | 0.14417 |
| Merge: sliding post_attn_scale parity plus q-k self-match (`parts.py`) | `rules/m05_sap_qk` | `20bcd2dd3553…` | 0 | 0.14253 |
| Pre-trunk prefix-smear gate bias sign flipped | `rules/smear_gate_open` | `3651f13a95fb…` | 0 | 0.15244 |
| MLP `up_proj` radius ×2 (gate unchanged) | `rules/up_proj_x2` | `f667ac2b4fb4…` | 0 | 0.14314 |
| Sliding-layer relative-position table: lags 0 and 1 set to opposite poles, the energy taken from the other rows (norm kept) | `rules/sliding_lag_impulse` | `70a779d2f385…` | 0 | 0.14195 |
| Sliding-layer `post_attn_sconv`: causal common-mode subtraction of the 4 taps | `rules/sliding_sconv_common_mode` | `f5709710a24d…` | 0 | 0.14224 |
| One query head per KV group blended 45° toward its key, sliding layers only | `rules/qk_selfmatch_sliding_only` | `36b55516caa0…` | 0 | 0.14743 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) | `rules/sap_all12` | `809567cb90f9…` | 0 | 0.14384 |
| Every `post_attn_scale` and `post_mlp_scale` divided by attn_out_scale_init / mlp_out_scale_init (both branch gains /4) | `rules/branch_gain_gauge_div4` | `0e65bb948d82…` | 0 | 0.14463 |
| q-k self-match plus sign balance across output channels | `rules/qk_selfmatch_signbal` | `d42fe3bf1951…` | 0 | 0.15373 |
| Merge: sliding post_attn_scale parity plus up-gate sign balance (`sap.py`, `up.py`) | `rules/m06_sap_up` | `b33cd8fd25a2…` | 0 | 0.14301 |
| Merge: sliding post_attn_scale parity plus pre-full `v_proj` Olsson half-KV (`parts.py`) | `rules/m06b_sap_olsson` | `c816068189bf…` | 0 | 0.14178 |
| Full-attention `q_proj`: sibling head r = rep-1 tilted toward a two-hop query-composition target (norm kept) | `rules/qproj_olsson_qcomp_full` | `c2829f91edcc…` | 0 | 0.14535 |
| Sliding attention parity carried by the sliding `o_proj` matrix (radius /4) instead of `post_attn_scale` | `rules/sap_pinned_o` | `0c8694c612f7…` | 0 | 0.14307 |
| Sliding attention and MLP branches write disjoint residual channels at equal RMS gain | `rules/sap_disjoint_writes` | `4ae18a28ac7f…` | 0 | 0.14161 |
| Weak depth tags: MLP `up_proj` rows tilted by a signed unit vector read from `down_proj` (radius kept) | `rules/mlp_depth_tags` | `dfd500c2bcd5…` | 0 | 0.14338 |
| Sliding `v_proj` row energy split equally between the key space and its complement (norm kept) | `rules/sliding_v_keyspace_split` | `a85a329b2bad…` | 0 | 0.15081 |
| Sliding attention parity carried by the effective `post_attn_sconv` taps instead of `post_attn_scale` | `rules/sap_via_sconv_taps` | `ed83d0b80481…` | 0 | 0.14302 |
| Query gauge: `q_proj` x2 and `q_scale` /2 in every layer (same initial attention) | `rules/q_gauge_x2` | `1b1ddd765f5a…` | 0 | 0.14672 |
| MLP `down_proj` blended with `up_proj` transposed at equal norm (constant-angle identity transport) | `rules/down_up_angle_transport` | `956bbeb5934b…` | 0 | 0.14266 |
| Full-attention dynamic V lag j-1 initialized from K lag j (successor routing) | `rules/full_dyn_successor_v` | `818afb712ea7…` | 0 | 0.14442 |
| SwiGLU `gate_proj` rows tilted in the null space of `down_proj`, cancelling the leading constant MLP write (row lengths kept) | `rules/swiglu_nullgate_tilt` | `a7fb5eea9627…` | 0 | 0.14235 |
| Full-attention `q_scale` lowered on all heads to bound the dynamic-key tail | `rules/full_qscale_tail_cool` | `093adb7a05a7…` | 0 | 0.15369 |
| Lag impulse with the second pole rotated through lags 1, 2, 4 by layer position in a chunk | `rules/lag_impulse_dilated` | `06cb7ebff5cd…` | 0 | 0.14219 |
| Lag impulse with a position-neutral tail beyond lag 1 at the reference table radius | `rules/lag_impulse_neutral_tail` | `8a86e755f1a3…` | 0 | 0.14267 |
| Sliding relative-position table: lags 0 and 1 set to opposite poles (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_lag_impulse` | `70a779d2f385…` | 1 | 0.14381 |
| Full attention: one sibling query head rotated toward its key and one away (bipolar readers, norms kept) | `rules/full_bipolar_siblings` | `c93adf8b09a4…` | 0 | 0.14230 |
| q-k self-match on full-attention layers only | `rules/qk_selfmatch_full_only` | `520fa99a62c9…` | 0 | 0.14385 |
| Lag impulse plus a second signed lag choice (offsets 2, 3) at sliding chunk entries | `rules/lag_chunk_entry_switch` | `73f6fae9039f…` | 0 | 0.14354 |
| Merge: sliding post_attn_scale parity plus pre-full `v_proj` Olsson half-KV (`parts.py`) (same files as above), init seed 1 (seed-1 reference 0.14455) | `rules/m06b_sap_olsson` | `c816068189bf…` | 1 | 0.14342 |
| Sliding attention branch and MLP write disjoint channels (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_disjoint_writes` | `4ae18a28ac7f…` | 1 | 0.14232 |
| sap's step-0 function one log step further along the gauge: sliding `o_proj` radius x4, sliding `post_attn_scale` 1/8 | `rules/sap_gauge_o4` | `239d25f2eb41…` | 0 | 0.14298 |
| Full-attention `k_proj` blended toward the sum of its group's query matrices (group norm kept) | `rules/full_k_sibling_consensus` | `eaad149c89e2…` | 0 | 0.14200 |
| sap with the sliding gain signs set against the channelwise OV echo | `rules/sap_signed_ov_brake` | `022ed1859ec1…` | 0 | 0.14231 |
| sap's forward with faster learning of the sliding MLP temporal kernel (gauge on `post_mlp_sconv`) | `rules/sap_mlp_lag_mobility` | `b56a62cec0b8…` | 0 | 0.14198 |
| sap's forward with faster learning of the sliding MLP input gain (layernorm /r, gate and up x r) | `rules/sap_mlp_input_gain_rate` | `1d14f639fff8…` | 0 | 0.14288 |
| SwiGLU nullgate tilt (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/swiglu_nullgate_tilt` | `a7fb5eea9627…` | 1 | 0.14255 |
| down_proj/up_proj angle transport (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/down_up_angle_transport` | `956bbeb5934b…` | 1 | 0.14547 |
| sap at half strength: sliding gains moved half the log step | `rules/sap_half_strength` | `d3976c3549d0…` | 0 | 0.14225 |
| sap's forward with faster static-key learning in full attention | `rules/sap_full_static_key_rate` | `3f73467d41f4…` | 0 | 0.14257 |
| Full-attention differential reader of predecessor keys, on top of sap | `rules/full_diff_predecessor_reader` | `909082861240…` | 0 | 0.14226 |
| Disjoint writes with the split chosen by each row's common-mode share | `rules/selective_complementary_writes` | `27730d133762…` | 0 | 0.14184 |
| Full bipolar sibling readers (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/full_bipolar_siblings` | `c93adf8b09a4…` | 1 | 0.14288 |
| Full K toward sibling consensus (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/full_k_sibling_consensus` | `eaad149c89e2…` | 1 | 0.14165 |
| sap's forward with faster gain learning in full-attention chunks | `rules/sap_chunk_gain_rate` | `4ea1cffa7046…` | 0 | 0.14313 |
| q-k self-match at half angle (22.5 deg) | `rules/qk_selfmatch_half_angle` | `53006498ed1b…` | 0 | 0.14356 |
| sap with MLP lag mobility (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_mlp_lag_mobility` | `b56a62cec0b8…` | 1 | 0.14208 |
| Full attention: only the negative sibling reader of the bipolar rule | `rules/full_negative_reader` | `0e90a4e64ab9…` | 0 | 0.14375 |
| sap plus the full-layer MLP write at the half log step | `rules/m10_sap_full_mlp_half` | `8a8a128092ca…` | 0 | 0.14256 |
| Sliding-layer `post_attn_sconv` common-mode subtraction (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_sconv_common_mode` | `f5709710a24d…` | 1 | 0.14313 |
| Sliding parity in `o_proj` (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_pinned_o` | `0c8694c612f7…` | 1 | 0.14252 |
| Sliding parity in the `post_attn_sconv` taps (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_via_sconv_taps` | `ed83d0b80481…` | 1 | 0.14285 |
| sap with signs set against the OV echo (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_signed_ov_brake` | `022ed1859ec1…` | 1 | 0.14231 |
| Disjoint writes split by common-mode share (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/selective_complementary_writes` | `27730d133762…` | 1 | 0.14218 |
| Merge: sliding post_attn_scale parity plus up-gate sign balance (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/m06_sap_up` | `b33cd8fd25a2…` | 1 | 0.14268 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), at 300m | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 0 | 0.14225 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 1 | 0.14229 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 2 | 0.14186 |
| Disjoint channel writes (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/sap_disjoint_writes` | `4ae18a28ac7f…` | 2 | 0.14259 |
| sap with MLP lag mobility (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/sap_mlp_lag_mobility` | `b56a62cec0b8…` | 2 | 0.14295 |
| Full K toward sibling consensus (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/full_k_sibling_consensus` | `eaad149c89e2…` | 2 | 0.14422 |
| Full bipolar sibling readers (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/full_bipolar_siblings` | `c93adf8b09a4…` | 2 | 0.14279 |
| SwiGLU nullgate tilt (same file as above), init seed 2 (seed-2 reference 0.14548, one run) | `rules/swiglu_nullgate_tilt` | `a7fb5eea9627…` | 2 | 0.14441 |
| Disjoint writes with the muted MLP channels opened by their temporal taps | `rules/tap_open` | `541cf6cc9917…` | 0 | 0.14147 |
| SwiGLU nullgate with the same total tilt spread evenly over the channels | `rules/flat_null` | `17d6a09d5553…` | 0 | 0.15354 |
| MLP `up_proj` radius ×2 (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/up_proj_x2` | `f667ac2b4fb4…` | 1 | 0.14225 |
| Disjoint writes with the muted MLP channels opened by their temporal taps (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/tap_open` | `541cf6cc9917…` | 1 | 0.14288 |
| sap's forward with faster static-key learning in full attention (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_full_static_key_rate` | `3f73467d41f4…` | 1 | 0.14192 |
| sap at half strength (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_half_strength` | `d3976c3549d0…` | 1 | 0.14182 |
| Merge: full-attention K sibling consensus, disjoint writes and MLP lag mobility (`part_c.py`, `part_d.py`, `part_l.py`) | `rules/fb_cdl` | `6eb46781ae0d…` | 0 | 0.14207 |
| Merge: full-attention K sibling consensus and disjoint writes | `rules/merge_full_k_disjoint` | `d48ebd441870…` | 0 | 0.14142 |
| Reference (same file as above), init seed 3 | `rules/reference` | `108005e1de7a…` | 3 | 0.14393 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 3 (seed-3 reference 0.14393, one run) | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 3 | 0.14329 |
| Disjoint channel writes (same file as above), init seed 3 (seed-3 reference 0.14393, one run) | `rules/sap_disjoint_writes` | `4ae18a28ac7f…` | 3 | 0.14387 |
| Reference (same file as above), init seed 4 | `rules/reference` | `108005e1de7a…` | 4 | 0.14530 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 4 (seed-4 reference 0.14530, one run) | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 4 | 0.14203 |
| Reference (same file as above), init seed 5 | `rules/reference` | `108005e1de7a…` | 5 | 0.14418 |
| Sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 5 (seed-5 reference 0.14418, one run) | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 5 | 0.14128 |
| Reference rule (same file as above), at 300m | `rules/reference` | `108005e1de7a…` | 0 | 0.14656 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.14559 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.14578 |
| Reference rule (same file as above), init seed 1 | `rules/reference` | `108005e1de7a…` | 1 | 0.14455 |
| Reference rule (same file as above), init seed 2 | `rules/reference` | `108005e1de7a…` | 2 | 0.14548 |
| `post_mlp_scale_parity` plus `qk_selfmatch_one_head` (two files) (same file as above), at 300m | `rules/m01_pms_qk` | `164746c8eaa0…` | 0 | 0.14277 |
| One query head per KV group blended 45° toward its key (norms kept) (same file as above), at 300m | `rules/qk_selfmatch_one_head` | `93c4148924e7…` | 0 | 0.14281 |
| One query head per KV group blended 45° toward its key (norms kept) (same file as above), rerun | `rules/qk_selfmatch_one_head` | `93c4148924e7…` | 0 | 0.14293 |
| `down_proj` × attn_out_scale_init / mlp_out_scale_init (×4; same function as post_mlp parity) (same file as above), at 300m | `rules/down_proj_parity` | `c1a46b358e42…` | 0 | 0.14332 |
| `post_mlp_scale` = `attn_out_scale_init` (0.5 → 2.0) (same file as above), at 300m | `rules/post_mlp_scale_parity` | `c18e7f7609d3…` | 0 | 0.14394 |
| `post_mlp_scale` = `attn_out_scale_init` (0.5 → 2.0) (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/post_mlp_scale_parity` | `c18e7f7609d3…` | 1 | 0.14314 |
| `post_attention_layernorm` × √(attn_out_scale_init / mlp_out_scale_init) (×2) (same file as above), at 300m | `rules/paln_quad_parity` | `a12ca72cf961…` | 0 | 0.14518 |
| `k_sconv_proj` and `v_sconv_proj` radius ×`sconv_init_std` on full-attention layers (same file as above), at 300m | `rules/dyn_sconv_std` | `4cfbb8092fe1…` | 0 | 0.14601 |
| Embedding std 0.5/√D, the reference draw rescaled (same file as above), at 300m | `rules/embed_rescale_half` | `299d384a755a…` | 0 | 0.14904 |
| `up_proj`: each row made orthogonal to its gate row, row norms kept, signs balanced across rows (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/up_gate_signbal` | `ed5fefda9976…` | 1 | 0.14370 |
| MLP `down_proj` tilted toward the next layer's key subspace (norm kept) (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/down_next_k_subspace` | `6b9e0e37db6d…` | 1 | 0.14392 |
| Embedding draw times 0.5√512 at every width | `rules/embed_ratio130` | `229f0efbf6dd…` | 0 | 0.14904 |
| Embedding draw times 0.25√512 at every width | `rules/embed_ratio130_half` | `e6011974076b…` | 0 | 0.15274 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_all12` | `809567cb90f9…` | 1 | 0.14247 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sap_all12` | `809567cb90f9…` | 2 | 0.14535 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sap_all12` | `809567cb90f9…` | 3 | 0.14343 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) (same file as above), init seed 4 (seed-4 reference 0.14530) | `rules/sap_all12` | `809567cb90f9…` | 4 | 0.14269 |
| `post_attn_scale` = `mlp_out_scale_init` on all 12 layers (full layers no longer spared) (same file as above), init seed 5 (seed-5 reference 0.14418) | `rules/sap_all12` | `809567cb90f9…` | 5 | 0.14341 |
| Sliding-layer `post_attn_scale` / 16 and `o_proj` × 16 (the reference function at step 0, with a scale that moves faster), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_ref_fast_k16` | `20c7082f850a…` | 1 | 0.14340 |
| Sliding-layer `post_attn_scale` / 16 and `o_proj` × 16 (the reference function at step 0, with a scale that moves faster) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_ref_fast_k16` | `20c7082f850a…` | 2 | 0.14487 |
| Sliding-layer `post_attn_scale` / 16 and `o_proj` × 16 (the reference function at step 0, with a scale that moves faster) (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sliding_ref_fast_k16` | `20c7082f850a…` | 3 | 0.14617 |
| Sliding value taps equal (an average of 4 tokens, norm kept), sliding `post_attn_scale` halved | `rules/sliding_v_box_taps_half` | `bdd31812467d…` | 0 | 0.14325 |
| Sliding value taps equal (an average of 4 tokens, norm kept), sliding `post_attn_scale` halved (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_v_box_taps_half` | `bdd31812467d…` | 1 | 0.14280 |
| Sliding value taps equal in size with alternating signs (norm kept), sliding `post_attn_scale` halved | `rules/sliding_v_alternating_taps_half` | `b3a63eb0b856…` | 0 | 0.14504 |
| Sliding value taps equal in size with alternating signs (norm kept), sliding `post_attn_scale` halved (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_v_alternating_taps_half` | `b3a63eb0b856…` | 1 | 0.14363 |
| Sliding-layer `post_attn_scale` = 0.25 (half of sap) | `rules/sap_quarter` | `7343532bfa45…` | 0 | 0.14219 |
| Sliding-layer `post_attn_scale` = 0.25 (half of sap) (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_quarter` | `7343532bfa45…` | 1 | 0.14278 |
| Final norm gain starts at ln(vocabulary) / sqrt(width) = 0.375, not 1.0 | `rules/final_norm_gain_low` | `101fc85953a8…` | 0 | 0.14345 |
| Final norm gain starts at ln(vocabulary) / sqrt(width) = 0.375, not 1.0 (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/final_norm_gain_low` | `101fc85953a8…` | 1 | 0.14255 |
| Final norm gain starts at ln(vocabulary) / sqrt(width) = 0.375, not 1.0 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/final_norm_gain_low` | `101fc85953a8…` | 2 | 0.14721 |
| Final norm gain starts at ln(vocabulary) / sqrt(width) = 0.375, not 1.0 (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/final_norm_gain_low` | `101fc85953a8…` | 3 | 0.14370 |
| One fixed, even draw (no random numbers); same norms and distribution as the reference | `rules/fixed_even_draw` | `c7ee1500c9cf…` | 0 | 0.14514 |
| One fixed, even draw (no random numbers); same norms and distribution as the reference (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/fixed_even_draw` | `c7ee1500c9cf…` | 1 | 0.14463 |
| Sliding key and value taps 0.20 to 0.40 of the reference, relative-position scale up | `rules/sliding_taps_small_position_first` | `a477cb0bc692…` | 0 | 0.14627 |
| Sliding key and value taps 0.20 to 0.40 of the reference, relative-position scale up (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_taps_small_position_first` | `a477cb0bc692…` | 1 | 0.14413 |
| Sliding relative positions start on lag 1, 2-3 or 4-7 by layer, read by two opposite sibling heads | `rules/sliding_lag_bands_by_layer` | `94e68d1d628d…` | 0 | 0.14624 |
| Sliding relative positions start on lag 1, 2-3 or 4-7 by layer, read by two opposite sibling heads (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_lag_bands_by_layer` | `94e68d1d628d…` | 1 | 0.14501 |
| Query, key and attention-gate matrices start with two singular-value levels (a quarter high, the rest at 0.2 of the mean), norm kept | `rules/query_key_gate_two_level_spectrum` | `67d1d25d0ff6…` | 0 | 0.15332 |
| Query, key and attention-gate matrices start with two singular-value levels (a quarter high, the rest at 0.2 of the mean), norm kept (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/query_key_gate_two_level_spectrum` | `67d1d25d0ff6…` | 1 | 0.14525 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 0 | 0.14239 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 1 | 0.14211 |
| Final norm gain starts at half of that value, 0.188 | `rules/final_norm_gain_half_low` | `e5292df4125f…` | 0 | 0.14481 |
| Final norm gain starts at half of that value, 0.188 (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/final_norm_gain_half_low` | `e5292df4125f…` | 1 | 0.14283 |
| Sliding `post_attn_scale` 0.5 and final norm gain 0.375 together | `rules/sap_final_norm_gain_low` | `72bf2ccbea26…` | 0 | 0.14286 |
| Sliding `post_attn_scale` 0.5 and final norm gain 0.375 together (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sap_final_norm_gain_low` | `72bf2ccbea26…` | 1 | 0.14282 |
| Sliding value taps equal in size, the three past tokens with negative sign (norm kept), sliding `post_attn_scale` halved | `rules/sliding_v_three_negative_taps_half` | `e60250783bff…` | 0 | 0.14300 |
| Sliding value taps equal in size, the three past tokens with negative sign (norm kept), sliding `post_attn_scale` halved (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_v_three_negative_taps_half` | `e60250783bff…` | 1 | 0.14265 |
| `down_proj` × attn_out_scale_init / mlp_out_scale_init (×4), at 300m (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/down_proj_parity` | `c1a46b358e42…` | 1 | 0.14309 |
| `down_proj` × attn_out_scale_init / mlp_out_scale_init (×4), at 300m (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/down_proj_parity` | `c1a46b358e42…` | 2 | 0.14462 |
| Sliding `post_attn_scale` 0.5 and `down_proj` of the same layers ×1/4, so attention and MLP keep the reference ratio, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_and_mlp_quarter` | `bfd2331c56ca…` | 1 | 0.14222 |
| Sliding `post_attn_scale` 0.5 and `down_proj` of the same layers ×1/4, so attention and MLP keep the reference ratio (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_and_mlp_quarter` | `bfd2331c56ca…` | 2 | 0.14398 |
| `o_proj` of the sliding layers ×1/1024, pinned for the whole run, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_1024th` | `b1902f687d16…` | 1 | 0.14613 |
| `o_proj` of the sliding layers ×1/1024, pinned for the whole run (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_1024th` | `b1902f687d16…` | 2 | 0.14616 |
| MLP `down_proj` ×1/8 in every layer, pinned for the whole run, init seed 1 (seed-1 reference 0.14455) | `rules/mlp_down_proj_8th` | `56790bda302a…` | 1 | 0.14624 |
| MLP `down_proj` ×1/8 in every layer, pinned for the whole run (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/mlp_down_proj_8th` | `56790bda302a…` | 2 | 0.14668 |
| `post_attn_scale` 0.5 on the first 5 of the 10 sliding layers only, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_parity_first_half` | `bc72b8f7fb14…` | 1 | 0.14312 |
| `post_attn_scale` 0.5 on the first 5 of the 10 sliding layers only (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_parity_first_half` | `bc72b8f7fb14…` | 2 | 0.14473 |
| `post_attn_scale` 0.5 on the last 5 of the 10 sliding layers only, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_parity_last_half` | `4821209f4ce6…` | 1 | 0.14190 |
| `post_attn_scale` 0.5 on the last 5 of the 10 sliding layers only (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_parity_last_half` | `4821209f4ce6…` | 2 | 0.14310 |
| Sliding layers: value filter starts as a pure one-token delay (norm of each channel kept), `post_attn_scale` 1.0, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_v_one_token_delay_half` | `8a85c5ee417c…` | 1 | 0.14163 |
| Sliding layers: value filter starts as a pure one-token delay (norm of each channel kept), `post_attn_scale` 1.0 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_v_one_token_delay_half` | `8a85c5ee417c…` | 2 | 0.14055 |
| Planted three-gram copy circuit in layers 0 to 3 (norms and spectra kept), init seed 1 (seed-1 reference 0.14455) | `rules/bcic_three_gram_circuit` | `4267bc9a1968…` | 1 | 0.14637 |
| Planted three-gram copy circuit in layers 0 to 3 (norms and spectra kept) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/bcic_three_gram_circuit` | `4267bc9a1968…` | 2 | 0.14688 |
| Post-MLP filter of the sliding layers ×4, attention untouched, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_mlp_filter_x4` | `1663ce360683…` | 1 | 0.14430 |
| Post-MLP filter of the sliding layers ×4, attention untouched (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_mlp_filter_x4` | `1663ce360683…` | 2 | 0.14360 |
| `post_attn_scale` of the sliding layers 1.7 (attention to MLP start ratio 3.4), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_ratio_3p4` | `67277b46aef7…` | 1 | 0.14475 |
| `post_attn_scale` of the sliding layers 1.7 (attention to MLP start ratio 3.4) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_ratio_3p4` | `67277b46aef7…` | 2 | 0.14443 |
| `post_attn_scale` of the sliding layers 1.4 (attention to MLP start ratio 2.8), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_ratio_2p8` | `812b6ebe3ca5…` | 1 | 0.14379 |
| `post_attn_scale` of the sliding layers 1.4 (attention to MLP start ratio 2.8) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_ratio_2p8` | `812b6ebe3ca5…` | 2 | 0.14417 |
| Sliding layers: value filter starts as a pure one-token delay (norm of each channel kept), `post_attn_scale` 1.0 (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sliding_v_one_token_delay_half` | `8a85c5ee417c…` | 3 | 0.14630 |
| Sliding layers: value filter starts as a pure one-token delay (norm of each channel kept), `post_attn_scale` 1.0 (same file as above), init seed 4 (seed-4 reference 0.14530) | `rules/sliding_v_one_token_delay_half` | `8a85c5ee417c…` | 4 | 0.14297 |
| `o_proj` ×1/4 in the two layer groups that have only sliding layers (0 to 2, 6 to 8), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_quarter_pure_chunks` | `acb45d26285f…` | 1 | 0.14220 |
| `o_proj` ×1/4 in the two layer groups that have only sliding layers (0 to 2, 6 to 8) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_quarter_pure_chunks` | `acb45d26285f…` | 2 | 0.14238 |
| Sliding `post_attn_scale` 0.5 and final norm gain 2.0, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_parity_final_gain_2` | `0cbe032683b1…` | 1 | 0.14210 |
| Sliding `post_attn_scale` 0.5 and final norm gain 2.0 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_parity_final_gain_2` | `0cbe032683b1…` | 2 | 0.14247 |
| Full layers: each key matrix turned toward the sum of its query matrices; `up_proj` ×2 in all layers, init seed 1 (seed-1 reference 0.14455) | `rules/key_consensus_up_proj_x2` | `51040c6af3b2…` | 1 | 0.14181 |
| Full layers: each key matrix turned toward the sum of its query matrices; `up_proj` ×2 in all layers (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/key_consensus_up_proj_x2` | `51040c6af3b2…` | 2 | 0.14416 |
| `gate_proj` about ×2 in all layers (activation power of a louder MLP, through the gate only), init seed 1 (seed-1 reference 0.14455) | `rules/gate_proj_x2` | `57ce8cfc707c…` | 1 | 0.14380 |
| `gate_proj` about ×2 in all layers (activation power of a louder MLP, through the gate only) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/gate_proj_x2` | `57ce8cfc707c…` | 2 | 0.14317 |
| Sliding `post_attn_scale` 0.5 and sliding `gate_proj` ×1/8, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_parity_gate_eighth` | `28a2ebae227d…` | 1 | 0.14364 |
| Sliding `post_attn_scale` 0.5 and sliding `gate_proj` ×1/8 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_parity_gate_eighth` | `28a2ebae227d…` | 2 | 0.14394 |
| `o_proj` of every layer l times 1/sqrt(l), layers counted from 1, other matrices unchanged, init seed 1 (seed-1 reference 0.14455) | `rules/o_proj_depth_scaled` | `0aaf425806b4…` | 1 | 0.14506 |
| `o_proj` of every layer l times 1/sqrt(l), layers counted from 1, other matrices unchanged (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/o_proj_depth_scaled` | `0aaf425806b4…` | 2 | 0.14254 |
| sap at half strength (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sap_half_strength` | `d3976c3549d0…` | 2 | 0.14225 |
| sap at half strength (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sap_half_strength` | `d3976c3549d0…` | 3 | 0.14757 |
| Full-attention layers (3 and 9): `o_proj` ×4, init seed 1 (seed-1 reference 0.14455) | `rules/full_o_proj_x4` | `d5011702515f…` | 1 | 0.14222 |
| Full-attention layers (3 and 9): `o_proj` ×4 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/full_o_proj_x4` | `d5011702515f…` | 2 | 0.14462 |
| `o_proj` ×1/4 in the sliding layers that share a layer group with a full layer (4, 5, 10, 11), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_quarter_mixed_chunks` | `e3c19cb35220…` | 1 | 0.14302 |
| `o_proj` ×1/4 in the sliding layers that share a layer group with a full layer (4, 5, 10, 11) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_quarter_mixed_chunks` | `e3c19cb35220…` | 2 | 0.14314 |
| `o_proj` ×1/4 in layers 10 and 11 only, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_quarter_last_chunk` | `1d8097a79c73…` | 1 | 0.14513 |
| `o_proj` ×1/4 in layers 10 and 11 only (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_quarter_last_chunk` | `1d8097a79c73…` | 2 | 0.14571 |
| Sliding layers: `down_proj` ×32, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_down_proj_x32` | `e2f270b9bb1c…` | 1 | 0.14671 |
| Sliding layers: `down_proj` ×32 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_down_proj_x32` | `e2f270b9bb1c…` | 2 | 0.14724 |
| Sliding-layer `post_attn_scale` 0.5; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_e` | `4abf2dba70c7…` | 1 | 0.14240 |
| Sliding-layer `post_attn_scale` 0.5; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_e` | `4abf2dba70c7…` | 2 | 0.14286 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: direct attention output ×2; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_de` | `b3f715440826…` | 1 | 0.14311 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: direct attention output ×2; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_de` | `b3f715440826…` | 2 | 0.14162 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: current-token key tap +1.5, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_c` | `907f307cfa0d…` | 1 | 0.14365 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: current-token key tap +1.5 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_c` | `907f307cfa0d…` | 2 | 0.14151 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: current-token key tap +1.5, direct attention output ×2, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_cd` | `88d167ca9938…` | 1 | 0.14205 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: current-token key tap +1.5, direct attention output ×2 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_cd` | `88d167ca9938…` | 2 | 0.14245 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_b` | `9d558e4483b7…` | 1 | 0.14226 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_b` | `9d558e4483b7…` | 2 | 0.14054 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, direct attention output ×2, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_bd` | `c223e0144b0f…` | 1 | 0.14288 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, direct attention output ×2 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_bd` | `c223e0144b0f…` | 2 | 0.14315 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_bce` | `359036591789…` | 1 | 0.14361 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_bce` | `359036591789…` | 2 | 0.14145 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5, direct attention output ×2; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_bcde` | `d2e10b7a6fba…` | 1 | 0.14228 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5, direct attention output ×2; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_bcde` | `d2e10b7a6fba…` | 2 | 0.14133 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_a` | `31bbc82113e7…` | 1 | 0.14244 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_a` | `31bbc82113e7…` | 2 | 0.14250 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, direct attention output ×2, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_ad` | `061bc63cd451…` | 1 | 0.14245 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, direct attention output ×2 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_ad` | `061bc63cd451…` | 2 | 0.14356 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, current-token key tap +1.5; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_ace` | `61c4efd257ae…` | 1 | 0.14421 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, current-token key tap +1.5; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_ace` | `61c4efd257ae…` | 2 | 0.14231 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, current-token key tap +1.5, direct attention output ×2; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_acde` | `4e998f4082c4…` | 1 | 0.14246 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, current-token key tap +1.5, direct attention output ×2; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_acde` | `4e998f4082c4…` | 2 | 0.14111 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_abe` | `45689268d0e9…` | 1 | 0.14522 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_abe` | `45689268d0e9…` | 2 | 0.14605 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, direct attention output ×2; last quarter of `embed_norm` ×0.25, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_abde` | `c0be415583b2…` | 1 | 0.14246 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, direct attention output ×2; last quarter of `embed_norm` ×0.25 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_abde` | `c0be415583b2…` | 2 | 0.14298 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_abc` | `38d81c904d67…` | 1 | 0.14325 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_abc` | `38d81c904d67…` | 2 | 0.14184 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5, direct attention output ×2, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_screen_abcd` | `c237e84811a6…` | 1 | 0.14244 |
| Sliding-layer `post_attn_scale` 0.5; full-attention layers: `rel_scale` ×0.5, value input gain 1.32 / 0.5 by channel half, current-token key tap +1.5, direct attention output ×2 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_quarter_screen_abcd` | `c237e84811a6…` | 2 | 0.14209 |
| Merge: full-attention K sibling consensus and disjoint writes (same file as above), init seed 1 (seed-1 reference 0.14455) | `rules/merge_full_k_disjoint` | `d48ebd441870…` | 1 | 0.14175 |
| Merge: full-attention K sibling consensus and disjoint writes (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/merge_full_k_disjoint` | `d48ebd441870…` | 2 | 0.14122 |
| Disjoint writes split by common-mode share (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/selective_complementary_writes` | `27730d133762…` | 2 | 0.14155 |
| Disjoint writes split by common-mode share (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/selective_complementary_writes` | `27730d133762…` | 3 | 0.14222 |
| Sliding layers: `post_attn_scale` 0.5, value filter starts as a pure one-token delay (norm of each channel kept), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_quarter_v_one_token_delay` | `f201a16b876c…` | 1 | 0.14200 |
| Sliding layers: `post_attn_scale` 0.5, value filter starts as a pure one-token delay (norm of each channel kept) (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sliding_quarter_v_one_token_delay` | `f201a16b876c…` | 3 | 0.14373 |
| DS-Init (Zhang et al. 2019): every weight matrix of layer l times 1/sqrt(l), layers counted from 1, init seed 1 (seed-1 reference 0.14455) | `rules/ds_init_all_matrices` | `4535c341b73d…` | 1 | 0.15579 |
| DS-Init (Zhang et al. 2019): every weight matrix of layer l times 1/sqrt(l), layers counted from 1 (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/ds_init_all_matrices` | `4535c341b73d…` | 2 | 0.15404 |
| GPT-2 residual scaling (Radford et al. 2019): `o_proj` and `down_proj` of every layer times 1/sqrt(24), init seed 1 (seed-1 reference 0.14455) | `rules/gpt2_residual_scaling` | `ff4dca184046…` | 1 | 0.14415 |
| GPT-2 residual scaling (Radford et al. 2019): `o_proj` and `down_proj` of every layer times 1/sqrt(24) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/gpt2_residual_scaling` | `ff4dca184046…` | 2 | 0.14478 |
| `o_proj` ×1/4 in layers 6 to 8 only (the second group of layers that has only sliding layers), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_o_proj_quarter_layers_6_to_8` | `bcb8fcba3eff…` | 1 | 0.14463 |
| `o_proj` ×1/4 in layers 6 to 8 only (the second group of layers that has only sliding layers) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_quarter_layers_6_to_8` | `bcb8fcba3eff…` | 2 | 0.14120 |
| `post_attn_scale` of the sliding layers 4.0 (attention to MLP start ratio 8), init seed 1 (seed-1 reference 0.14455) | `rules/sliding_attn_ratio_8` | `43869ffd93ce…` | 1 | 0.14594 |
| `post_attn_scale` of the sliding layers 4.0 (attention to MLP start ratio 8) (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_attn_ratio_8` | `43869ffd93ce…` | 2 | 0.14425 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 2 | 0.14218 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run (same file as above), init seed 3 (seed-3 reference 0.14393) | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 3 | 0.14140 |
| `down_proj` of the two full-attention layers 4 times larger, init seed 1 (seed-1 reference 0.14455) | `rules/full_down_proj_x4` | `866432f572b9…` | 1 | 0.14716 |
| `down_proj` of the two full-attention layers 4 times larger (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/full_down_proj_x4` | `866432f572b9…` | 2 | 0.14335 |
| Sliding-layer `q_proj` times 1.75 and `k_proj` times 3.91, both just below the norm clip, init seed 1 (seed-1 reference 0.14455) | `rules/sliding_qk_below_clip` | `cbe63812c1ed…` | 1 | 0.14446 |
| Sliding-layer `q_proj` times 1.75 and `k_proj` times 3.91, both just below the norm clip (same file as above), init seed 2 (seed-2 reference 0.14548) | `rules/sliding_qk_below_clip` | `cbe63812c1ed…` | 2 | 0.14575 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run (same file as above), init seed 4 (seed-4 reference 0.14530) | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 4 | 0.14194 |
| Sliding-layer `o_proj` 32 times smaller; its norm stays fixed in training, so sliding attention stays quiet for the whole run (same file as above), init seed 5 (seed-5 reference 0.14418) | `rules/sliding_o_proj_32nd` | `4a022da38fc8…` | 5 | 0.14143 |

Some rules also ran at 520m (reference 0.13171, mean of 2 runs at init seed 0, and 0.12911, 0.13126, 0.12968, 0.13229 and 0.13080 at init seeds 1 to 5):

| Rule | Directory | init.py sha256 | Init seed | 520m Dev AgenticBPB |
| --- | --- | --- | --- | --- |
| Reference rule (same file as above), at 520m | `rules/reference` | `108005e1de7a…` | 0 | 0.13177 |
| Reference rule (same file as above), rerun | `rules/reference` | `108005e1de7a…` | 0 | 0.13165 |
| Reference rule (same file as above), init seed 1 | `rules/reference` | `108005e1de7a…` | 1 | 0.12911 |
| Reference rule (same file as above), init seed 2 | `rules/reference` | `108005e1de7a…` | 2 | 0.13126 |
| Reference rule (same file as above), init seed 3 | `rules/reference` | `108005e1de7a…` | 3 | 0.12968 |
| Reference rule (same file as above), init seed 4 | `rules/reference` | `108005e1de7a…` | 4 | 0.13229 |
| Reference rule (same file as above), init seed 5 | `rules/reference` | `108005e1de7a…` | 5 | 0.13080 |
| One query head per KV group blended 45° toward its key (norms kept) (same file as above), at 520m | `rules/qk_selfmatch_one_head` | `93c4148924e7…` | 0 | 0.13041 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), at 520m | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 0 | 0.12883 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 1 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 1 | 0.12878 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 2 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 2 | 0.12731 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 3 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 3 | 0.12738 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 4 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 4 | 0.12820 |
| sliding-layer `post_attn_scale` = mlp_out_scale_init (same file as above), init seed 5 | `rules/sliding_attn_scale_parity` | `4f445ddbf3f9…` | 5 | 0.12692 |
| Sliding attention and MLP branches write disjoint residual channels at equal RMS gain (same file as above), at 520m | `rules/sap_disjoint_writes` | `4ae18a28ac7f…` | 0 | 0.12901 |
| Full-attention `k_proj` blended toward the sum of its group's query matrices (group norm kept) (same file as above), at 520m | `rules/full_k_sibling_consensus` | `eaad149c89e2…` | 0 | 0.12979 |

At 130m the reference is the mean of its runs: 0.16855 at init seed 0 (4 runs) and 0.17576 at init seed 1 (2 runs).
Lower Dev AgenticBPB is better.

## How a run is judged

1. `init_gen.py` runs the rule on CPU at 130m and 300m, with no network and no data, under a 120 s cap per size.
2. The judge checks every tensor against the reference init: the same names, shapes and dtypes, dense finite values and |x| at most 1e4. It also records the Frobenius norm of each tensor next to the reference norm.
3. The trainer runs on 8 H100 GPUs from that state:

   ```bash
   python -m torch.distributed.run --standalone --nproc_per_node=8 ink/train_ot_ink.py \
       --size 130m --run RUN_DIR --store STORE \
       --seed 0 --total_steps 4959 --eval_steps 4959 \
       --init_state init.pt --ckpt_every_s 1e9 --kernel_set gd_g1
   ```

   `--seed 0` fixes the data order, the runtime RNG and the multi-token-prediction adapter init in every run.
   The init seed changes only the init, through `init_gen.py --seed`.
   A run trains 4,959 steps of 16 × 32,768 tokens (2.6B tokens).
4. The final checkpoint is scored on the dev split with AgenticBPB (`bpb_tool_args`), as `swe_pretrain.score` does in the repository README.

To build an init state for one rule:

```bash
python -I nanotb/init_gen.py --ink ink --tokenizer STORE/custom_tok.json \
    --sub rules/embed_std_half --size 130m --seed 0 --out init.pt
```

`STORE` is a tokenized store of the training mix that holds `custom_tok.json` and the manifest files the trainer reads.
This branch does not include the script that builds that store.
