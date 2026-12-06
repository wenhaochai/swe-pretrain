#!/usr/bin/env python3
"""Validate a SWE-PreTrain submission directory and pack it into a deterministic <= 64 MiB `.tar.gz` archive.

Usage:
    python scripts/pack.py <submission_dir> <out.tar.gz>
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

MAX_BYTES = 64 * 1024 * 1024
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "runs", "logs", "out", "ckpt", "checkpoints", "wandb"}
SKIP_EXTS = {".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".sqsh"}


def die(msg):
    sys.exit(f"pack.py: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(sub_dir, out_path, check_syntax=True):
    sub_dir = os.path.abspath(sub_dir)
    if not os.path.isdir(sub_dir):
        die(f"{sub_dir}: not a directory")
    for req in ("train.py", "model.py"):
        if not os.path.isfile(os.path.join(sub_dir, req)):
            die(f"{sub_dir} is missing required file {req}")
    for forbidden in ("swe_pretrain", "swe_pretrain.py"):
        if os.path.exists(os.path.join(sub_dir, forbidden)):
            die(f"{sub_dir} must not contain {forbidden} (the judge provides swe_pretrain)")

    files = []
    for root, dirs, fns in os.walk(sub_dir):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(fns):
            if fn.startswith(".") or os.path.splitext(fn)[1].lower() in SKIP_EXTS:
                continue
            p = os.path.join(root, fn)
            if os.path.islink(p):
                die(f"symlink not allowed in submission directory: {p}")
            rel = os.path.relpath(p, sub_dir)
            if check_syntax and fn.endswith(".py"):
                try:
                    compile(Path(p).read_bytes(), rel, "exec")
                except (SyntaxError, ValueError, TypeError) as exc:
                    die(f"syntax error in {rel}:\n{exc}")
            files.append((p, rel))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
            with tarfile.open(mode="w", fileobj=gz_f, format=tarfile.PAX_FORMAT) as tf:
                for p, rel in files:
                    info = tf.gettarinfo(p, arcname=rel)
                    info.uid = 0
                    info.gid = 0
                    info.uname = "root"
                    info.gname = "root"
                    info.mtime = 0
                    info.mode = 0o755 if (info.mode & 0o111) else 0o644
                    info.pax_headers = {}
                    with open(p, "rb") as f:
                        tf.addfile(info, f)

    size = os.path.getsize(out_path)
    if size > MAX_BYTES:
        os.remove(out_path)
        die(f"archive is {size / (1024 * 1024):.1f} MiB, over the 64 MiB payload limit")
    digest = sha256_file(out_path)
    return {"archive": os.path.abspath(out_path), "bytes": size, "files": len(files), "submission_sha256": digest}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("submission_dir")
    ap.add_argument("out_archive")
    ap.add_argument("--no-syntax-check", action="store_true")
    a = ap.parse_args()
    info = pack(a.submission_dir, a.out_archive, check_syntax=not a.no_syntax_check)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
