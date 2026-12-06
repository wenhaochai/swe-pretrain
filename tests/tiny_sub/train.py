"""Minimal fast CPU/GPU submission trainer used by tests/test_judge_cpu.py.

  torchrun --standalone --nproc_per_node=1 train.py --data DIR --out DIR --seed S

TINY_SECONDS / TINY_T / TINY_B override the default clocked training duration, context length, and batch size.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from model import Tiny, V
from swe_pretrain import clock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)

    seconds = float(os.environ.get("TINY_SECONDS", "2.0"))
    T = int(os.environ.get("TINY_T", "64"))
    B = int(os.environ.get("TINY_B", "2"))

    torch.manual_seed(a.seed)
    net = Tiny(context=T, causal=True).to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index] if cuda else None)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)

    toks = np.memmap(os.path.join(a.data, "train", "tokens.bin"), dtype=np.uint32, mode="r")
    rng = np.random.default_rng(a.seed * 1000 + rank)

    clock.init(a.out)
    step = 0
    while True:
        starts = rng.integers(0, max(1, len(toks) - T - 1), B)
        xy = torch.from_numpy(np.stack([toks[s:s + T + 1] for s in starts]).astype(np.int64) % V).to(device)
        clock.start()
        logits = ddp(xy[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, V), xy[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        go = clock.stop()
        step += 1
        done = torch.tensor([0 if go and clock.total() < seconds else 1], dtype=torch.int32, device=device)
        dist.broadcast(done, 0)
        if done.item():
            break

    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        torch.save(net.state_dict(), os.path.join(a.out, "tiny.pt"))
        with open(os.path.join(a.out, "tiny.json"), "w") as f:
            json.dump({"context": T, "causal": True, "seed": a.seed, "kind": "transformer"}, f)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
