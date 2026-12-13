#!/usr/bin/env python3
"""Campaign `init`: run a submission's init rule and save the resulting state_dict (UNTRUSTED code runs here).

    python -I init_gen.py --ink DIR --tokenizer custom_tok.json --sub DIR --size 130m --seed 0 --out init.pt

The judge launches this only inside the Level-2 sandbox (`nanotb.gau2_sandbox.wrap_cmd`, CPU only, no network, no data:
the mounts are the frozen model code, the tokenizer file, the submission and one writable output dir). Steps:
  1. build the frozen `Inkling2Mini` for `--size` on CPU and run the reference `model.init_weights(seed)`;
  2. build `cfg` (`nanotb.init_common.make_cfg`);
  3. arm a guard (Python audit hook) that refuses Python-level file writes, process creation, sockets, ctypes and any
     file read outside the submission dir and the Python runtime. It is defense in depth behind the judge's static check:
     C-level I/O (e.g. torch's own file writers) raises no audit event, so the sandbox is the boundary;
  4. `torch.manual_seed(seed)`, import `<sub>/init.py` and call `init_weights(model, cfg, seed)` under `torch.no_grad()`;
  5. disarm the guard and `torch.save(model.state_dict(), --out)`.
Exit 0 and print one JSON line (`init_gen_ok`) on success; any exception exits non-zero.
"""
import argparse
import json
import os
import sys
import time

_ALLOWED_READ_ROOTS = []
_ARMED = [False]
_BLOCKED_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                   "pty.spawn", "socket.", "ctypes.", "os.kill", "os.killpg", "signal.pthread_kill", "shutil.", "os.remove",
                   "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.link", "os.symlink", "os.truncate",
                   "os.utime", "os.unlink", "os.putenv", "os.unsetenv", "urllib.Request", "http.client.connect",
                   "ftplib.", "smtplib.", "imaplib.", "poplib.", "nntplib.", "telnetlib.", "webbrowser.", "sys.settrace",
                   "sys.setprofile", "sys.addaudithook", "pickle.find_class", "mmap.__new__")


def _path_ok(path):
    try:
        p = os.path.realpath(os.fsdecode(path))
    except Exception:
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in _ALLOWED_READ_ROOTS)


def _guard(event, args):
    if not _ARMED[0]:
        return
    if event == "open":
        path, mode = args[0], args[1]
        if isinstance(path, int):
            raise PermissionError("init guard: opening a file descriptor is not allowed")
        m = mode if isinstance(mode, str) else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = any(ch in m for ch in "wax+") or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            raise PermissionError(f"init guard: writing files is not allowed ({path!r})")
        if not _path_ok(path):
            raise PermissionError(f"init guard: reading outside the submission dir is not allowed ({path!r})")
        return
    if event in ("os.listdir", "os.scandir", "glob.glob", "os.walk"):
        if args and args[0] is not None and not _path_ok(args[0]):
            raise PermissionError(f"init guard: listing outside the submission dir is not allowed ({args[0]!r})")
        return
    for b in _BLOCKED_EVENTS:
        if event == b or (b.endswith(".") and event.startswith(b)) or (not b.endswith(".") and event.startswith(b + ".")):
            raise PermissionError(f"init guard: {event} is not allowed in an init rule")


def _runtime_roots(extra):
    roots = set()
    for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if p:
            roots.add(os.path.realpath(p))
    for p in sys.path:
        if p and os.path.isdir(p) and ("site-packages" in p or "dist-packages" in p or p.startswith(sys.base_prefix)):
            roots.add(os.path.realpath(p))
    for p in extra:
        roots.add(os.path.realpath(p))
    roots.update({"/dev/null", "/dev/urandom", "/proc/self", "/sys/devices/system/cpu"})
    return sorted(roots)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ink", required=True, help="frozen trainer dir (train_ot_ink.py, code/)")
    ap.add_argument("--tokenizer", required=True, help="custom_tok.json")
    ap.add_argument("--sub", required=True, help="submission dir holding init.py")
    ap.add_argument("--size", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4") or 4))
    a = ap.parse_args()
    t0 = time.time()
    sys.dont_write_bytecode = True
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.dirname(here) not in sys.path:
        sys.path.insert(0, os.path.dirname(here))
    import random
    import numpy as np
    import torch
    torch.set_num_threads(max(1, a.threads))
    from nanotb import init_common as IC

    model, _, _ = IC.build_model(a.ink, a.tokenizer, a.size, device="cpu")
    IC.reference_init(model, a.seed)
    cfg = IC.make_cfg(model, a.size)
    t_ref = time.time() - t0

    sub = os.path.realpath(a.sub)
    init_py = os.path.join(sub, "init.py")
    if not os.path.isfile(init_py):
        raise FileNotFoundError("the submission has no init.py")
    import importlib.util
    import importlib.machinery  # noqa: F401  (pre-import before the guard is armed)
    _ALLOWED_READ_ROOTS[:] = _runtime_roots([sub])
    sys.path.insert(0, sub)
    out_abs = os.path.abspath(a.out)
    os.chdir(sub)   # read-only inside the sandbox: relative writes fail even through C-level I/O the guard cannot see
    sys.addaudithook(_guard)
    random.seed(a.seed)
    np.random.seed(a.seed % (2 ** 32))
    torch.manual_seed(a.seed)
    _ARMED[0] = True
    try:
        spec = importlib.util.spec_from_file_location("init", init_py)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["init"] = mod
        spec.loader.exec_module(mod)
        fn = getattr(mod, "init_weights", None)
        if not callable(fn):
            raise AttributeError("init.py must define init_weights(model, cfg, seed)")
        with torch.no_grad():
            fn(model, cfg, int(a.seed))
    finally:
        _ARMED[0] = False
    t_rule = time.time() - t0 - t_ref
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(sd, out_abs)
    print(json.dumps({"init_gen_ok": True, "size": a.size, "seed": a.seed, "params": len(sd),
                      "ref_seconds": round(t_ref, 2), "rule_seconds": round(t_rule, 2),
                      "total_seconds": round(time.time() - t0, 2)}), flush=True)


if __name__ == "__main__":
    main()
