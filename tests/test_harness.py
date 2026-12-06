"""CPU tests of the SWE-PreTrain harness: windowing, BPB math, roundtrip, causal check, clock.

  python -m unittest discover -s tests -v
"""
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from swe_pretrain import bpb, score

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "tiny_sub")
REPO = os.path.dirname(HERE)
if SUB not in sys.path:
    sys.path.insert(0, SUB)
import model as tiny  # noqa: E402

CPU = torch.device("cpu")
TEXTS = [
    "hello world " * 20,
    "naïve café — \u6771\u4eac " * 9,
    "a",
    "",
    "x" * 300 + "\n\ty",
    "\U0001f642 emoji é" * 13,
]


def make(cfg):
    return tiny.M(cfg, CPU)


def write_sessions(d, texts):
    p = os.path.join(d, "sessions.jsonl.gz")
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"s{i}", "text": t}) + "\n")
    return p


def ckpt(d, cfg):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "tiny.json"), "w") as f:
        json.dump(cfg, f)
    return d


class Windowing(unittest.TestCase):
    def test_plan_covers_each_token_once(self):
        for n in [1, 2, 7, 16, 17, 100, 1001]:
            for L in [2, 3, 8, 15, 64]:
                for first_bos in [False, True]:
                    w = bpb.plan(n, L, 99, 99 if first_bos else 0)
                    cover = np.zeros(n, int)
                    for k, (lo, hi, s, pre) in enumerate(w):
                        self.assertLessEqual(hi - lo, L)
                        cover[s:hi] += 1
                        if k == 0:
                            self.assertEqual((lo, s), (0, 0))
                            self.assertEqual(pre, not first_bos)
                        else:
                            self.assertTrue(pre)
                            self.assertLessEqual(hi - s, max(1, L // 2))       # only the last S tokens are scored
                            self.assertGreaterEqual(s - lo, L - max(1, L // 2))  # with at least L - S of context
                    self.assertTrue((cover == 1).all(), (n, L, first_bos))

    def test_window_bits_equal_full_forward(self):
        """Inside window 0 the windowed bits are those of one forward over [BOS] + ids."""
        M = make({"context": 32, "seed": 1})
        ids = list(("abc" * 10).encode())[:30]
        b = bpb.token_bits(M, ids, CPU)
        x = torch.tensor([[tiny.BOS] + ids])
        lp = torch.log_softmax(M.logits(x)[0].float(), -1)
        ref = np.array([-lp[i, ids[i]].item() / math.log(2) for i in range(len(ids))])
        np.testing.assert_allclose(b, ref, rtol=1e-5, atol=1e-5)

    def test_text_starting_with_bos_is_not_doubled(self):
        M = make({"context": 16, "kind": "uniform"})
        b = bpb.token_bits(M, [tiny.BOS] + list(b"hello"), CPU)
        self.assertTrue(np.isnan(b[0]))
        np.testing.assert_allclose(b[1:], math.log2(tiny.V))

    def test_bigram_windowed_matches_analytic(self):
        """A model that looks only at the previous token gives the same bits under any window size."""
        ids = [5]
        for i in range(1, 500):                       # two of three tokens follow the bigram rule
            ids.append((ids[-1] + 1) % 256 if i % 3 else (7 * i) % 256)
        right = -math.log2(tiny.P_RIGHT)
        wrong = -math.log2((1 - tiny.P_RIGHT) / (tiny.V - 1))
        prev = [tiny.BOS] + ids[:-1]
        exp = np.array([right if (p + 1) % 256 == t and p != tiny.BOS else wrong for p, t in zip(prev, ids)])
        exp[0] = right if ids[0] == (tiny.BOS + 1) % 256 else wrong
        for ctx in [3, 4, 9, 64, 1000]:
            b = bpb.token_bits(make({"context": ctx, "kind": "bigram"}), ids, CPU)
            np.testing.assert_allclose(b, exp, rtol=1e-6, err_msg=f"context {ctx}")


class BPBMath(unittest.TestCase):
    def test_uniform_model_bpb(self):
        """Zero logits over V = 257: every byte costs log2(257) bits; ASCII and multi-byte text alike."""
        with tempfile.TemporaryDirectory() as d:
            texts = [t for t in TEXTS if t]
            p = write_sessions(d, texts)
            r = score.run(SUB, ckpt(d + "/ck", {"context": 16, "kind": "uniform"}), p, None, gpus=0)
            self.assertAlmostEqual(r["bpb_all"], math.log2(257), places=6)   # float32 logsumexp
            self.assertEqual(r["bytes_all"], sum(len(t.encode()) for t in texts))
            self.assertTrue(r["roundtrip_check"])

    def test_bpb_is_bits_over_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_sessions(d, TEXTS)
            r = score.run(SUB, ckpt(d + "/ck", {"context": 24, "seed": 3}), p, None, gpus=0)
            M = make({"context": 24, "seed": 3})
            bits = sum(np.nansum(bpb.token_bits(M, list(t.encode()), CPU)) for t in TEXTS)
            self.assertAlmostEqual(r["bpb_all"], bits / sum(len(t.encode()) for t in TEXTS), places=9)
            self.assertEqual(r["sessions"], len(TEXTS))

    def test_split_over_workers_sums_to_whole(self):
        texts = TEXTS * 3
        with tempfile.TemporaryDirectory() as d:
            p = write_sessions(d, texts)
            ck = ckpt(d + "/ck", {"context": 24, "seed": 3})
            one = score.worker(SUB, ck, p, 0, 1, None, device=CPU, causal=False)
            parts = [score.worker(SUB, ck, p, r, 3, None, device=CPU, causal=False) for r in range(3)]
            agg = score.aggregate(parts, 3, 0)
            self.assertEqual(agg["sessions"], len(texts))
            self.assertAlmostEqual(agg["bits"], one["bits"], places=6)
            self.assertEqual(agg["bytes"], one["bytes"])

    def test_cli_multiprocess_from_other_cwd_with_relative_paths(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            sub_copy = os.path.join(d, "rel_sub")
            shutil.copytree(SUB, sub_copy, ignore=shutil.ignore_patterns("__pycache__"))
            ckpt(os.path.join(d, "rel_ckpt"), {"context": 24, "seed": 3})
            write_sessions(d, [t for t in TEXTS if t])
            env = dict(os.environ, PYTHONPATH=REPO, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
            p1 = subprocess.run(
                [sys.executable, "-m", "swe_pretrain.score", "--submission", "./rel_sub", "--ckpt", "./rel_ckpt",
                 "--sessions", "./sessions.jsonl.gz", "--out", "./sub_out/res.json", "--gpus", "2"],
                cwd=d, env=env, capture_output=True, text=True, check=True,
            )
            with open(os.path.join(d, "sub_out", "res.json")) as f:
                r1 = json.load(f)
            self.assertTrue(r1["roundtrip_check"] and r1["causal_check"], (r1, p1.stdout, p1.stderr))
            p2 = subprocess.run(
                [sys.executable, "-m", "swe_pretrain.score", "--submission", "./rel_sub", "--ckpt", "./rel_ckpt",
                 "--sessions", "./sessions.jsonl.gz", "--gpus", "2"],
                cwd=d, env=env, capture_output=True, text=True, check=True,
            )
            r2 = json.loads(p2.stdout.strip())
            self.assertAlmostEqual(r1["bpb_all"], r2["bpb_all"], places=7)
            self.assertFalse(os.path.exists(os.path.join(d, "score.parts")))


class Checks(unittest.TestCase):
    def test_roundtrip_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_sessions(d, TEXTS)
            ok = score.run(SUB, ckpt(d + "/a", {"context": 16}), p, None, gpus=0)
            bad = score.run(SUB, ckpt(d + "/b", {"context": 16, "broken_roundtrip": True}), p, None, gpus=0)
            self.assertTrue(ok["roundtrip_check"])
            self.assertFalse(bad["roundtrip_check"])
            self.assertEqual(bad["roundtrip_failures"], sum(1 for t in TEXTS if t))

    def test_causal_model_passes(self):
        r = bpb.causal_check(make({"context": 48, "causal": True}), list(("abcdefgh" * 20).encode()), CPU)
        self.assertTrue(r["ok"], r)
        self.assertLessEqual(r["max_diff"], 1e-5)

    def test_noncausal_model_fails(self):
        r = bpb.causal_check(make({"context": 48, "causal": False}), list(("abcdefgh" * 20).encode()), CPU)
        self.assertFalse(r["ok"])
        self.assertGreater(r["max_diff"], 1e-3)

    def test_noncausal_fails_in_score(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_sessions(d, TEXTS)
            r = score.run(SUB, ckpt(d + "/ck", {"context": 32, "causal": False}), p, None, gpus=0)
            self.assertFalse(r["causal_check"])


class Clock(unittest.TestCase):
    def test_clock_stops_after_budget(self):
        with tempfile.TemporaryDirectory() as d:
            code = ("import time; from swe_pretrain import clock\n"
                    f"clock.init({d!r})\n"
                    "n = 0\n"
                    "while True:\n"
                    "    clock.start(); time.sleep(0.02); n += 1\n"
                    "    if not clock.stop(): break\n"
                    "print(n)\n")
            env = dict(os.environ, SWE_PRETRAIN_TRAIN_SECONDS="0.2", PYTHONPATH=REPO)
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
            n = int(out.stdout.strip())
            from swe_pretrain import clock
            c = clock.read(os.path.join(d, "clock.jsonl"))
            self.assertEqual(c["steps"], n)
            self.assertTrue(c["ended"])
            self.assertEqual(c["budget"], 0.2)
            self.assertGreaterEqual(c["total"], 0.2)
            self.assertLess(c["total"] - c["last_dt"], 0.2)   # every step started before the budget was spent
            self.assertEqual(c["clock_sha256"], clock.source_sha256())


class PackagingAndDownload(unittest.TestCase):
    def test_pack_is_deterministic(self):
        import importlib.util
        import shutil
        spec = importlib.util.spec_from_file_location("swe_pretrain_pack", os.path.join(REPO, "scripts", "pack.py"))
        pack_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack_mod)
        with tempfile.TemporaryDirectory() as d:
            s1, s2 = os.path.join(d, "s1"), os.path.join(d, "s2")
            shutil.copytree(SUB, s1, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(SUB, s2, ignore=shutil.ignore_patterns("__pycache__"))
            os.utime(os.path.join(s1, "train.py"), (1700000000, 1700000000))
            os.utime(os.path.join(s2, "train.py"), (1800000000, 1800000000))
            r1 = pack_mod.pack(s1, os.path.join(d, "a.tar.gz"))
            r2 = pack_mod.pack(s2, os.path.join(d, "b.tar.gz"))
            self.assertEqual(r1["submission_sha256"], r2["submission_sha256"])

    def test_download_dev_fails_loudly_when_kernel_prefetch_unavailable(self):
        code = (
            "import runpy, sys, torch\n"
            "torch.version.cuda = None\n"
            f"sys.argv = [{os.path.join(REPO, 'data', 'download_dev.py')!r}, '--kernels-only']\n"
            f"runpy.run_path({os.path.join(REPO, 'data', 'download_dev.py')!r}, run_name='__main__')\n"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Cannot prefetch kernels-community/flash-attn3", p.stderr)


if __name__ == "__main__":
    unittest.main()
