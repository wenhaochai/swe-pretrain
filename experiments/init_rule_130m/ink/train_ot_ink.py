#!/usr/bin/env python3
"""Overtrain ladder trainer for Inkling 2 Mini (`130m, 300m, 520m, 1_2b, 520m_mix`).

    torchrun --standalone --nproc_per_node=8 train_ot_ink.py --size 130m --run RUN_DIR [--stop_step N] [--deadline UNIX_TS]

Starts from frozen `data_ref` v2 with:
  - Fastest validated exact-math Inkling 2 Mini kernels (`inkling_attn_fused` SPLIT_FAR + BIAS_MODE="hyb",
    `inkling_attnres_v2` fused BlockAttnRes+RMSNorm, `inkling_static_sconv`, `inkling_sconv`, `inkling_ckpt`,
    and SM90 396-CTA BF16 SMEM `FusedDenseBF16CE`).
  - Strictly validated data & training tricks (`SystemBodyMacro + IsoHomoCopyTikTok` V=32,768, compile-away 4-channel
    `DualSurface`, 9-category `ToolArgsTokenTagger` role/copy loss weights, context-only `HomoConj-CE`, detached
    `<tool_call>` `TF-MTP-{2,3}`, `head_drop=0.03` annealed after 0.82, ZeRO-1 `ShardedInklingMuonH` with
    `RowEq-AdamH=0.15`, `emb_wd=0.04`, step-based Linear WSD `wsd_decay=0.78, min_lr_frac=0.015`, `mom_cooldown=1`).
  - Exact ZeRO-1 sharded checkpoint & resume (`P_sh, pn_init, buf_sh, v_bufs, w_act_tot, head_sh, h_mu_sh, h_nu_sh,
    head_act_pad, adam, SWA/EMA, MTP adapter + AdamW, data cursor, and per-rank CPU/CUDA/NumPy RNG states`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "code")
for _p in (CODE_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model as M  # noqa: E402
import lexical as LEX  # noqa: E402
import inkling_sconv  # noqa: E402
import inkling_static_sconv  # noqa: E402
import inkling_ckpt  # noqa: E402
import cuda_kernels as CK  # noqa: E402
import optim_zero1 as OZ  # noqa: E402

DEFAULT_STORE = "data/nanotb_overtrain_inkling"
EXTRA_SUBSETS = ["a"] + [f"b{i}" for i in range(1, 6)] + [f"c{i}" for i in range(1, 13)] + ["d1", "d2"]
ALL_SOURCES = ["train"] + EXTRA_SUBSETS

# Non-embedding parameter counts matched (<0.4%) to Marin/Qwen3 overtrain ladder
SIZES = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, data_mode="all",
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, data_mode="all",
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0, data_mode="all",
    ),
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=2.0 * (128.0 ** 0.5), batch=32, micro=1, act_ckpt=1, data_mode="all",
    ),
    "520m_res": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0, data_mode="res1",
    ),
    "520m_mix": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0, data_mode="mix",
    ),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--run", required=True)
    ap.add_argument("--store", default=DEFAULT_STORE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.90)  # frozen data_ref v2 default
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=0, help="Global windows per step; 0 = size default")
    ap.add_argument("--sources", default="all")
    ap.add_argument("--micro", type=int, default=0, help="Windows per GPU per fwd/bwd; 0 = size default")
    ap.add_argument("--act_ckpt", type=int, default=-1, help="Split activation checkpointing; -1 = size default")
    ap.add_argument("--n_evals", type=int, default=10)
    ap.add_argument("--eval_steps", default="")
    ap.add_argument("--total_steps", type=int, default=0)
    ap.add_argument("--stop_step", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--save_s", type=float, default=600.0)
    ap.add_argument("--ckpt_every_s", type=float, default=3600.0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--warmup_before_load", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--backend", default="")
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET[size] (default 'gd_joint_opt'); 'gd_g1' enables Gluon sm_90 band at hd=64; 'gd_g1h128' adds zero-spill Gluon sm_90 band at hd=128; 'gd_a2' adds the A2 hd=128 band kernels; 'v2_base' selects legacy set.",
    )
    ap.add_argument(
        "--ckpt_mode",
        default="auto",
        choices=["auto", "split", "sac_full"],
        help="Activation checkpoint mode when act_ckpt is on: 'auto' uses M.SIZE_CKPT_MODE[size] (default 'split'); 'sac_full' is A10 selective activation checkpointing (code/sac_ckpt.py).",
    )
    ap.add_argument(
        "--sconv_a4",
        default="auto",
        choices=["auto", "0", "1"],
        help="A4 short-conv kernels inside sac_full (code/a4_sconv.py): 'auto' uses M.SIZE_SCONV_A4[size] when ckpt_mode is sac_full (default off).",
    )
    ap.add_argument("--mem_log", type=int, default=0, help="1 = every rank prints its peak allocated/reserved GiB at each log step")
    ap.add_argument("--init_state", default="", help="init campaign: state_dict (torch.save) loaded strictly right after model.init_weights(seed)")
    return ap.parse_args()


def build_model_config(size: str, ctok: M.CopyTikTok, T: int, act_ckpt: bool) -> dict:
    s = SIZES[size]
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    L = int(s["layers"])
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=int(s["hidden"]),
        inter=int(s["inter"]),
        heads=int(s["heads"]),
        kv_heads=int(s["kv_heads"]),
        head_dim=int(s["head_dim"]),
        qk_l2_clip_threshold=float(s["qk_l2_clip"]),
        seq_len=int(T),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=3,
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


# ------------------------------------------------ Stream & Loader (exact train_ot.py order + pre-tagged uint8 cats)
class InklingStream:
    """Shuffled, concatenated CopyTikTok uint16 + 9-category uint8 stream read by window without materializing it."""

    def __init__(self, store_dir: str, data_mode: str, sources: list[str], seed: int, T: int):
        self.toks, self.cats = [], []
        starts, lens, src = [], [], []
        for k, name in enumerate(sources):
            d = os.path.join(store_dir, data_mode, name)
            off = np.load(os.path.join(d, "offsets.npy"))
            if len(off) == 0:
                self.toks.append(np.zeros(0, dtype=np.uint16))
                self.cats.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(off[-1, 1])
            tm = np.memmap(os.path.join(d, "tokens.u16"), dtype=np.uint16, mode="r", shape=(n_t,))
            cm = np.memmap(os.path.join(d, "cats.u8"), dtype=np.uint8, mode="r", shape=(n_t,))
            self.toks.append(tm)
            self.cats.append(cm)
            starts.append(off[:, 0])
            lens.append(off[:, 1] - off[:, 0])
            src.append(np.full(len(off), k, dtype=np.int16))
        if starts:
            starts_a = np.concatenate(starts)
            lens_a = np.concatenate(lens)
            src_a = np.concatenate(src)
        else:
            raise RuntimeError(f"Empty stream for mode={data_mode} sources={sources}")
        perm = np.random.default_rng(seed).permutation(len(lens_a))
        self.start = starts_a[perm]
        self.len = lens_a[perm]
        self.src = src_a[perm]
        self.cum = np.concatenate([[0], np.cumsum(self.len, dtype=np.int64)])
        self.sessions = int(len(lens_a))
        self.tokens = int(self.cum[-1])
        self.T = int(T)
        self.n = self.tokens // self.T
        if self.n <= 0:
            raise RuntimeError(f"Stream tokens {self.tokens} < seq_len {self.T}")

    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = w * self.T, (w + 1) * self.T
        k = int(np.searchsorted(self.cum, lo, "right")) - 1
        out_t = np.empty(self.T, dtype=np.int64)
        out_c = np.empty(self.T, dtype=np.uint8)
        pos = lo
        while pos < hi:
            a = pos - int(self.cum[k])
            take = min(int(self.len[k] - a), hi - pos)
            s0 = int(self.start[k] + a)
            sk = int(self.src[k])
            dst0 = pos - lo
            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]
            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]
            pos += take
            k += 1
        return out_t, out_c


class InklingLoader:
    """Background prefetch loader: Levanter linear window permutation `(a * i + b) % n`, slice `[rank*bl : (rank+1)*bl]`."""

    def __init__(self, stream: InklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):
        self.st = stream
        self.n = stream.n
        rng = np.random.default_rng(data_seed)
        if self.n == 1:
            self.a, self.b = 1, 0
        else:
            while True:
                a = int(rng.integers(1, self.n))
                if math.gcd(a, self.n) == 1:
                    break
            self.a, self.b = a, int(rng.integers(0, self.n))
        self.B = int(B)
        self.bl = self.B // int(world)
        self.lo = int(rank) * self.bl
        self.pin = bool(pin)
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))
            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats = self.q.get()
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

    def stop(self):
        self._stop.set()


# ------------------------------------ Detached-Head `<tool_call>` Multi-Token Prediction Adapter (`data_ref` v2)
class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        in_d = self.d * (1 + int(n_ctx_toks))
        mid = max(256, self.d // 2)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_d, mid, bias=False)
        self.w_cand = torch.nn.Linear(in_d, mid, bias=False)
        self.w_proj = torch.nn.Linear(mid, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# ------------------------------------ Step-Based Linear WSD + Auxiliary Loss Schedules (`TIME_SCHEDULE = 0`)
def step_wsd_schedule(
    step_1idx: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
):
    t_frac = min(1.0, max(0.0, (float(step_1idx) - 0.5) / float(max(1, total_steps))))
    warm = min(1.0, float(step_1idx) / float(max(1, warmup_steps)))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)
    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return t_frac, lr, af, mom_cd_frac


def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.15):
    anneal_start = 0.60
    anneal_min_dead = 0.15
    anneal_min_src = max(0.50, float(anneal_min))
    stage1_end = 0.12
    stage2_end = 0.65

    if t_frac <= anneal_start:
        af_dead = 1.0
        af_src = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

    p_cal = min(1.0, max(0.0, (t_frac - stage2_end) / 0.20))
    w6_cur = (1.0 - p_cal) * 1.24 + p_cal * 1.00
    w7_cur = (1.0 - p_cal) * 0.96 + p_cal * 1.00

    if t_frac >= stage2_end:
        stg12_scale = 0.0
    elif t_frac <= stage1_end:
        stg12_scale = 1.0
    else:
        stg12_scale = 1.0 - (t_frac - stage1_end) / max(1e-6, stage2_end - stage1_end)

    beta_conj = (0.10 * stg12_scale) if has_conj_vocab else 0.0
    lam2 = (0.12 * stg12_scale) if use_mtp else 0.0
    lam3 = (0.06 * stg12_scale) if use_mtp else 0.0
    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))
    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop


# ------------------------------------ Exact ZeRO-1 Multi-Rank Checkpoint & Spec 8.2 Eval Export
def _capture_rng_state(device: torch.device) -> dict:
    st = {
        "torch_cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
    }
    if device.type == "cuda":
        st["torch_cuda"] = torch.cuda.get_rng_state(device)
    return st


def _restore_rng_state(st: dict, device: torch.device):
    torch.set_rng_state(st["torch_cpu"].cpu())
    np.random.set_state(st["numpy"])
    if device.type == "cuda" and "torch_cuda" in st:
        torch.cuda.set_rng_state(st["torch_cuda"].cpu(), device)


def save_ckpt_distributed(
    ck_dir: str,
    rank: int,
    world: int,
    device: torch.device,
    model: M.Inkling2Mini,
    opt: OZ.ShardedInklingMuonH,
    mtp_mod: ToolCallMTPAdapter | None,
    mtp_opt: torch.optim.Optimizer | None,
    meta_dict: dict,
):
    tmp = ck_dir + ".tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
    if world > 1:
        dist.barrier()

    rank_payload = {
        "opt_rank": opt.rank_state_dict(),
        "rng": _capture_rng_state(device),
    }
    torch.save(rank_payload, os.path.join(tmp, f"rank_{rank}.pt"))

    if rank == 0:
        shared_payload = {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "mtp_model": None if mtp_mod is None else {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
            "mtp_opt": None if mtp_opt is None else mtp_opt.state_dict(),
            "meta": meta_dict,
        }
        torch.save(shared_payload, os.path.join(tmp, "shared.pt"))
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, indent=2)

    if world > 1:
        dist.barrier()
    if rank == 0:
        old = ck_dir + ".old"
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(ck_dir):
            os.rename(ck_dir, old)
        os.rename(tmp, ck_dir)
        shutil.rmtree(old, ignore_errors=True)
    if world > 1:
        dist.barrier()


def load_ckpt_distributed(
    ck_dir: str,
    rank: int,
    device: torch.device,
    model: M.Inkling2Mini,
    opt: OZ.ShardedInklingMuonH,
    mtp_mod: ToolCallMTPAdapter | None,
    mtp_opt: torch.optim.Optimizer | None,
) -> dict:
    shared_sd = torch.load(os.path.join(ck_dir, "shared.pt"), map_location="cpu", weights_only=False)
    rank_sd = torch.load(os.path.join(ck_dir, f"rank_{rank}.pt"), map_location="cpu", weights_only=False)
    r0_opt_sd = rank_sd["opt_rank"] if rank == 0 else torch.load(os.path.join(ck_dir, "rank_0.pt"), map_location="cpu", weights_only=False)["opt_rank"]

    model.load_state_dict({k: v.to(device) for k, v in shared_sd["model"].items()}, strict=True)
    opt.load_rank_state_dict(rank_sd["opt_rank"], r0_opt_sd)

    if mtp_mod is not None and shared_sd.get("mtp_model") is not None:
        mtp_mod.load_state_dict({k: v.to(device) for k, v in shared_sd["mtp_model"].items()}, strict=True)
    if mtp_opt is not None and shared_sd.get("mtp_opt") is not None:
        mtp_opt.load_state_dict(shared_sd["mtp_opt"])
        for st_val in mtp_opt.state.values():
            for k, v in list(st_val.items()):
                if torch.is_tensor(v):
                    st_val[k] = v.to(device)

    _restore_rng_state(rank_sd["rng"], device)
    model.mark_weights_dirty()
    return shared_sd["meta"]


def save_eval_distributed(
    eval_dir: str,
    rank: int,
    world: int,
    opt: OZ.ShardedInklingMuonH,
    mcfg: dict,
    ctok_src_path: str,
    meta_dict: dict,
):
    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface, `config.json`, `custom_tok.json`) WITHOUT mutating live training state."""
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    if rank == 0:
        assert folded_sd is not None
        tmp = eval_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        torch.save(folded_sd, os.path.join(tmp, "model.pt"))
        cfg_export = dict(mcfg)
        cfg_export["checkpoint_loop"] = False
        with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model": cfg_export, "meta": meta_dict}, f, indent=2)
        shutil.copy2(ctok_src_path, os.path.join(tmp, "custom_tok.json"))
        if os.path.exists(eval_dir):
            shutil.rmtree(eval_dir)
        os.rename(tmp, eval_dir)
    if world > 1:
        dist.barrier()


def distributed_checksum(opt: OZ.ShardedInklingMuonH, world: int, device: torch.device) -> float:
    s_loc = sum(float(v.detach().double().abs().sum().item()) for v in opt.P_sh.values())
    s_loc += float(opt.head_sh.detach().double().abs().sum().item())
    t_v = torch.tensor([s_loc], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(t_v, op=dist.ReduceOp.SUM)
    s_adam = sum(float(p.detach().double().abs().sum().item()) for p in opt.adam_params)
    return float(t_v.item()) + s_adam


def main():
    args = parse()
    backend = args.backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available() and backend == "nccl":
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    S = SIZES[args.size]
    T = int(args.seq_len)
    B = int(args.batch) if int(args.batch) > 0 else int(S["batch"])
    assert B % world == 0, f"Global batch {B} not divisible by world {world}"
    bl = B // world
    micro = int(args.micro) if int(args.micro) > 0 else int(S["micro"])
    act_ckpt = bool(args.act_ckpt if args.act_ckpt >= 0 else S["act_ckpt"])
    assert bl % micro == 0, f"Per-rank windows {bl} not divisible by micro {micro}"
    n_micro = bl // micro
    N_micro = micro * T

    # Wire selected exact-math kernel set (`gd_joint_opt` default; `gd_g1`, `gd_g1h128`, and `v2_base` selectable)
    kernel_set = M.configure_kernel_set(args.kernel_set, size=args.size)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = kernel_set in ("gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    ckpt_mode = inkling_ckpt.set_mode(M.resolve_ckpt_mode(args.ckpt_mode, size=args.size))
    sconv_a4 = bool(act_ckpt) and M.resolve_sconv_a4(args.sconv_a4, size=args.size, ckpt_mode=ckpt_mode)
    sconv_bwd_choice = {}
    if device.type == "cuda":
        if kernel_set in ("gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2") and hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(S["hidden"]), int(S["kv_heads"]) * int(S["head_dim"])})
            obj = [None, []]
            if rank == 0:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj = [ch, ln]
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
            if rank == 0:
                for line in sconv_bwd_lines:
                    print(line, flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        else:
            inkling_static_sconv.BWD_IMPL.clear()
    if args.compile and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()
        if act_ckpt and ckpt_mode == "sac_full":
            inkling_ckpt.sac_ckpt.compile_helpers()
    if sconv_a4:
        import a4_sconv
        a4_sconv.setup(M, compile_fns=bool(args.compile and device.type == "cuda"))
        inkling_ckpt.sac_ckpt.set_a4(True)
        if rank == 0:
            print(f"[a4] sconv_a4 on: parts={a4_sconv.PARTS} res3_bwd={a4_sconv.RES3_BWD_CFG} "
                  f"kv_fwd={a4_sconv.KV_FWD_CFG} kv_bwd={a4_sconv.KV_BWD_CFG} "
                  f"dyn_fwd={a4_sconv.DYN_FWD_CFG} dyn_bwd={a4_sconv.DYN_BWD_CFG}", flush=True)

    ctok_path = os.path.join(args.store, "custom_tok.json")
    ctok = M.CopyTikTok.load(ctok_path)
    eos_id = int(ctok.eos_id)
    phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

    sources = ALL_SOURCES if args.sources == "all" else [x.strip() for x in args.sources.split(",") if x.strip()]
    data_mode = S["data_mode"]
    stream = InklingStream(args.store, data_mode, sources, args.seed, T)
    total = int(args.total_steps) if int(args.total_steps) > 0 else (stream.n // B)
    assert total >= 1, f"total_steps={total} < 1"
    evals = (
        [int(x) for x in args.eval_steps.split(",") if x.strip()]
        if args.eval_steps
        else [max(1, round(k * total / args.n_evals)) for k in range(1, args.n_evals + 1)]
    )

    mcfg = build_model_config(args.size, ctok, T, act_ckpt=act_ckpt)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(args.seed)
    if args.init_state:
        _init_sd = torch.load(args.init_state, map_location="cpu", weights_only=True)
        model.load_state_dict(_init_sd, strict=True)
        del _init_sd
        for _k, _v in model.state_dict().items():
            assert bool(torch.isfinite(_v).all()), f"--init_state: non-finite tensor {_k}"

    # Compile-away 4-channel DualSurface (`InSurface` + `SurfHead`)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    if device.type == "cuda":
        CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    # MuP 1/sqrt(D) + SDE critical-batch scaling `(B / 16)**0.35` matching data_ref v2
    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total // 100))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
    mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(args.seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_numel = sum(p.numel() for p in mtp_params)
    mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm

    def _make_mtp_opt():
        return torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda"),
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(args.ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    # 9-Category LUTs (`data_ref` v2)
    man_map = {"all": "all_manifest.json", "res1": "res1_manifest.json", "mix": "mix_manifest.json"}
    man_file = os.path.join(args.store, man_map.get(data_mode, "all_manifest.json"))
    adapted = {"w_tc_shell": 0.36, "w_reply": 0.28, "anneal_min": 0.15}
    if os.path.isfile(man_file):
        adapted.update(json.loads(open(man_file, encoding="utf-8").read()).get("adapted_weights", {}))
    w_tc_shell = float(adapted["w_tc_shell"])
    w_reply = float(adapted["w_reply"])
    anneal_min = float(adapted["anneal_min"])

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
            step_1idx=step_1idx,
            total_steps=total,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )

        # Precompute step-wide targets, weights, and MTP selections across all `n_micro` micro-batches
        # so `W_step = AVG_ranks(sum_m w_m)` makes `n_micro >= 1` mathematically identical to full-batch!
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
        micro_inputs = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.to(torch.float32)

            ids_1d = ids_2d.reshape(-1)
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()

            w_m = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
            w_tot_sum = w_tot_sum + w_m.sum()

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_m = torch.where(use_conj, raw_phi, -1)
            else:
                conj_m = None

            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap_micro, N_loc - 1)
                    jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                    _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_tot_sum = w2_tot_sum + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap_micro, N_loc - 2)
                    jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                    _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_tot_sum = w3_tot_sum + w3_sel.sum()

            micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            if p.grad is not fv:
                p.grad = fv
        head_works.clear()
        if gW_acc is not None:
            gW_acc.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
        args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
        args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

        W_det = opt.head_act.detach() if mtp_active else None
        emb_det = None
        if mtp_active:
            emb_det = model.embed.weight.detach()
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = (m_i == n_micro - 1)
            h = model.hidden(ids_1d, cu, mx)
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)

            if n_micro == 1:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                if is_last:
                    if world > 1 and dist.get_backend() != "gloo":
                        head_works.append(
                            dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )
                    elif world > 1:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

            args_nll_sum = args_nll_sum + args_stats_out[0]
            args_cnt_sum = args_cnt_sum + args_stats_out[1]
            loss_step = loss_step + loss_m.detach()

            tot_m = loss_m
            if mtp_active:
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt_1d.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt_1d.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3

            tot_m.backward()

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        st = opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()

        args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

    # Optional Inductor/Triton compile warmup BEFORE restoring RNG/checkpoint state so resume is 100% bit-exact!
    if args.warmup_before_load and args.compile and device.type == "cuda":
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        del init_sd, init_mtp_sd
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    # Deterministic per-rank runtime RNG seed prior to checkpoint load (if fresh start)
    torch.manual_seed(133700 + args.seed * 100 + rank)
    np.random.seed(133700 + args.seed * 100 + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

    ck_dir = os.path.join(args.run, "ckpt", "latest")
    step = 0
    if os.path.exists(os.path.join(ck_dir, "meta.json")):
        saved_meta = load_ckpt_distributed(ck_dir, rank, device, model, opt, mtp_mod, mtp_opt)
        step = int(saved_meta["step"])
        assert int(saved_meta["total_steps"]) == total and saved_meta["size"] == args.size, (
            f"Checkpoint mismatch: saved ({saved_meta['size']}, {saved_meta['total_steps']}) vs ({args.size}, {total})"
        )
        cs = distributed_checksum(opt, world, device)
        if rank == 0:
            saved_cs = float(saved_meta["checksum"])
            print(f"resumed step {step} from {ck_dir}; checksum {cs:.6f} (saved {saved_cs:.6f})", flush=True)
            assert abs(cs - saved_cs) <= 1e-9 * max(1.0, abs(cs)), f"Checksum mismatch on resume: {cs} vs {saved_cs}"

    nxt = [e for e in evals if e > step]
    stop = min([total] + nxt[:1] + ([int(args.stop_step)] if int(args.stop_step) > 0 else []))
    if step >= total:
        if rank == 0:
            print("already done", flush=True)
        dist.destroy_process_group()
        return

    pc = model.param_counts()
    tok_step = B * T
    if rank == 0:
        os.makedirs(args.run, exist_ok=True)
        plan = {
            "size": args.size,
            "data_mode": data_mode,
            "model": mcfg,
            "params": {
                "total": pc["total_params"],
                "non_embedding": pc["non_embed_params"],
                "embedding": pc["embed_params"],
                "lm_head": pc["lm_head_params"],
            },
            "sources": sources,
            "sessions": stream.sessions,
            "stream_tokens": stream.tokens,
            "windows": stream.n,
            "batch_windows": B,
            "micro": micro,
            "n_micro": n_micro,
            "act_ckpt": int(act_ckpt),
            "tokens_per_step": tok_step,
            "total_steps": total,
            "eval_steps": evals,
            "peak_lr": peak_lr,
            "peak_adam_lr": peak_adam_lr,
            "peak_mtp_lr": peak_mtp_lr,
            "warmup_steps": warmup_steps,
            "wsd_decay": 0.78,
            "min_lr_frac": 0.015,
            "seed": args.seed,
            "lr_mult": args.lr_mult,
            "kernel_set": kernel_set,
            "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
        }
        if act_ckpt:
            plan["ckpt_mode"] = ckpt_mode
        if sconv_a4:
            plan["sconv_a4"] = True
        if kernel_set in ("gd_g1", "gd_g1h128", "gd_a2"):
            plan["gl_pick_rank0"] = {
                f"{k[0]}|sl={int(k[1])}|w={k[2]}|rel={k[3]}|H={k[4][0]},HD={k[4][1]}": getattr(fn, "__name__", str(fn))
                for k, fn in getattr(M.inkling_attn_fused, "_GL_STATE", {}).items()
            }
        with open(os.path.join(args.run, "plan.json"), "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)
        print("PLAN", json.dumps(plan), f"segment {step} -> {stop}", flush=True)
        logf = open(os.path.join(args.run, "train_log.jsonl"), "a", buffering=1, encoding="utf-8")
    else:
        logf = None

    loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=step, pin=(device.type == "cuda"))

    def _gl_pick_dict() -> dict[str, str]:
        return {
            f"{k[0]}|sl={int(k[1])}|w={k[2]}|rel={k[3]}|H={k[4][0]},HD={k[4][1]}": getattr(fn, "__name__", str(fn))
            for k, fn in getattr(M.inkling_attn_fused, "_GL_STATE", {}).items()
        }

    def make_meta(cur_step: int) -> dict:
        cs_val = distributed_checksum(opt, world, device)
        meta = {
            "step": int(cur_step),
            "tokens_seen": int(cur_step * tok_step),
            "total_steps": int(total),
            "size": args.size,
            "data_mode": data_mode,
            "kernel_set": kernel_set,
            "time": time.time(),
            "checksum": cs_val,
        }
        if act_ckpt:
            meta["ckpt_mode"] = ckpt_mode
        if sconv_a4:
            meta["sconv_a4"] = True
        if kernel_set in ("gd_g1", "gd_g1h128", "gd_a2") and device.type == "cuda":
            meta["gl_pick_rank0"] = _gl_pick_dict()
        return meta

    model.train()
    t_seg = time.time()
    t_ck = t_seg
    losses, t_log, n_log = [], time.time(), 0
    reason = "stop"

    while step < stop:
        ids_bl, cats_bl = loader.next(device)
        loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
        step += 1
        losses.append(loss)
        n_log += 1

        if step % args.log_every == 0 or step <= 3 or step == stop:
            ls = torch.stack(losses).float().mean().item()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t_log) / max(1, n_log)
            if rank == 0:
                mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                rec = {
                    "step": step,
                    "tokens": step * tok_step,
                    "loss": round(ls, 6),
                    "args_nll": round(args_nll, 6),
                    "lr_factor": round(lr_fac, 6),
                    "step_s": round(dt, 5),
                    "tok_s": round(tok_step / max(1e-6, dt), 1),
                    "mem_gb": round(mem_gb, 2),
                    **{k: round(float(v.item()), 4) for k, v in st.items()},
                }
                print(json.dumps(rec), flush=True)
                assert logf is not None
                logf.write(json.dumps(rec) + "\n")
            if args.mem_log and device.type == "cuda":
                print("MEM " + json.dumps({
                    "rank": rank, "step": step,
                    "alloc_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3),
                    "reserved_gb": round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 3),
                }), flush=True)
            if not math.isfinite(ls):
                raise SystemExit(f"non-finite loss at step {step}")
            losses, t_log, n_log = [], time.time(), 0

        if step % 10 and step < stop:
            continue
        flag = torch.tensor([0, 0], dtype=torch.int64, device=device)
        if rank == 0:
            now = time.time()
            flag[0] = int(bool(args.deadline) and now > args.deadline - args.save_s)
            flag[1] = int(now - t_ck > args.ckpt_every_s)
        if world > 1:
            dist.broadcast(flag, 0)
        if int(flag[0].item()):
            reason = "deadline"
            break
        if int(flag[1].item()) and step < stop:
            m_cur = make_meta(step)
            save_ckpt_distributed(ck_dir, rank, world, device, model, opt, mtp_mod, mtp_opt, m_cur)
            if rank == 0:
                print(f"checkpoint step {step}", flush=True)
            t_ck = time.time()

    loader.stop()
    m_end = make_meta(step)
    if step in evals:
        save_eval_distributed(
            os.path.join(args.run, "eval", f"step_{step:07d}"),
            rank, world, opt, mcfg, ctok_path, m_end,
        )
    save_ckpt_distributed(ck_dir, rank, world, device, model, opt, mtp_mod, mtp_opt, m_end)
    if rank == 0:
        if kernel_set in ("gd_g1", "gd_g1h128", "gd_a2"):
            plan["gl_pick_rank0"] = _gl_pick_dict()
            with open(os.path.join(args.run, "plan.json"), "w", encoding="utf-8") as f:
                json.dump(plan, f, indent=2)
        if logf is not None:
            logf.close()
        print(
            "SEGMENT_END",
            json.dumps({
                "step": step,
                "reason": reason,
                "seconds": round(time.time() - t_seg, 2),
                "checksum": m_end["checksum"],
            }),
            flush=True,
        )
    if world > 1:
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
