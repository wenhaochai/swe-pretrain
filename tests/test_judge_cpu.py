"""CPU end-to-end tests of swe_pretrain.judge with tests/tiny_sub on synthetic data.

  python -m unittest discover -s tests -v
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SUB = os.path.join(HERE, "tiny_sub")


def synth_texts(n, seed):
    rng = np.random.default_rng(seed)
    words = ["ls", "cd", "git", "status", "python", "train.py", "error", "ok", "def", "return", "λ", "\u6570\u636e"]
    out = []
    for i in range(n):
        body = " ".join(rng.choice(words, size=int(rng.integers(20, 80))))
        call = json.dumps({"name": "execute_bash", "arguments": {"command": f"echo {i} && {body[:24]}"}})
        out.append(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
            + f"task {i}: " + body
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
            + "<think>\nplan\n</think>\n"
            + body[::-1] + "\n"
            + f"<tool_call>\n{call}\n</tool_call><|eot_id|>"
        )
    return out


def write_split(d, texts, tok=True):
    os.makedirs(d, exist_ok=True)
    with gzip.open(os.path.join(d, "sessions.jsonl.gz"), "wt", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"r{i}-s{i}", "text": t}, ensure_ascii=False) + "\n")
    if tok:
        ids, off = [], []
        for t in texts:
            x = [256] + list(t.encode("utf-8"))
            off.append((len(ids), len(ids) + len(x)))
            ids.extend(x)
        np.asarray(ids, np.uint32).tofile(os.path.join(d, "tokens.bin"))
        np.save(os.path.join(d, "offsets.npy"), np.asarray(off, np.int64))


def make_data(root):
    write_split(os.path.join(root, "train"), synth_texts(24, 0))
    write_split(os.path.join(root, "dev"), synth_texts(4, 1))
    write_split(os.path.join(root, "heldout"), synth_texts(4, 2), tok=False)


def judge(args, env_extra):
    env = dict(os.environ, PYTHONPATH=REPO, TINY_T="64", TINY_B="2", CUDA_VISIBLE_DEVICES="", **env_extra)
    p = subprocess.run([sys.executable, "-m", "swe_pretrain.judge", "--nproc", "1", "--score-gpus", "0"] + args,
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    return p


class JudgeCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.data = os.path.join(cls.tmp, "data")
        make_data(cls.data)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_train_mode(self):
        out = os.path.join(self.tmp, "j_train")
        p = judge(["--mode", "train", "--submission", SUB, "--data", self.data, "--out", out],
                  {"SWE_PRETRAIN_TRAIN_SECONDS": "4", "TINY_SECONDS": "0.6"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertTrue(r["ok"], (r, p.stdout[-2000:], p.stderr[-2000:]))
        self.assertTrue(r["roundtrip_check"] and r["causal_check"] and r["offsets_check"])
        self.assertTrue(0 < r["dev_bpb_tool_args"] < 20)
        self.assertTrue(0 < r["dev_bpb"] < 20)
        self.assertGreaterEqual(r["train_seconds"], 0.6)
        self.assertLess(r["train_seconds"], 4 + r["seeds"]["0"]["last_step_seconds"])
        self.assertFalse(os.path.exists(os.path.join(out, "data", "heldout")))

    def test_final_mode_two_seeds(self):
        out = os.path.join(self.tmp, "j_final")
        p = judge(["--mode", "final", "--submission", SUB, "--data", self.data, "--out", out, "--heldout",
                   os.path.join(self.data, "heldout")], {"SWE_PRETRAIN_TRAIN_SECONDS": "4", "TINY_SECONDS": "0.5"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertTrue(r["ok"], (r, p.stdout[-2000:], p.stderr[-2000:]))
        self.assertAlmostEqual(r["bpb_mean"], (r["bpb_seed0"] + r["bpb_seed1"]) / 2)
        self.assertAlmostEqual(r["bpb_tool_args_mean"], (r["bpb_tool_args_seed0"] + r["bpb_tool_args_seed1"]) / 2)
        self.assertNotEqual(r["bpb_seed0"], r["bpb_seed1"])

    def test_train_mode_two_seeds(self):
        out = os.path.join(self.tmp, "j_train2")
        p = judge(["--mode", "train", "--submission", SUB, "--data", self.data, "--out", out, "--seeds", "0,1"],
                  {"SWE_PRETRAIN_TRAIN_SECONDS": "4", "TINY_SECONDS": "0.5"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertTrue(r["ok"], (r, p.stdout[-2000:], p.stderr[-2000:]))
        self.assertEqual(len(r["train_seconds"]), 2)
        self.assertAlmostEqual(r["dev_bpb_tool_args"], (r["dev_bpb_tool_args_seed0"] + r["dev_bpb_tool_args_seed1"]) / 2)
        self.assertAlmostEqual(r["dev_bpb_tool_args_mean"], r["dev_bpb_tool_args"])

    def test_budget_stops_training(self):
        """TINY_SECONDS above the budget: the clock ends the run at the budget, within one step."""
        out = os.path.join(self.tmp, "j_budget")
        judge(["--mode", "train", "--submission", SUB, "--data", self.data, "--out", out],
              {"SWE_PRETRAIN_TRAIN_SECONDS": "0.8", "TINY_SECONDS": "1000"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertTrue(r["ok"], r)
        s = r["seeds"]["0"]
        self.assertTrue(s["clock_ended"])
        self.assertGreaterEqual(s["train_seconds"], 0.8)
        self.assertLess(s["train_seconds"] - s["last_step_seconds"], 0.8)

    def _bad_submission(self, name, train_src):
        d = os.path.join(self.tmp, name)
        shutil.copytree(SUB, d, ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(d, "train.py"), "w") as f:
            f.write(train_src)
        return d

    def test_no_clock_fails(self):
        d = self._bad_submission("noclock", "print('trained without the clock')\n")
        out = os.path.join(self.tmp, "j_noclock")
        judge(["--mode", "train", "--submission", d, "--data", self.data, "--out", out], {"SWE_PRETRAIN_TRAIN_SECONDS": "2"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertFalse(r["ok"])
        self.assertIn("clock.jsonl", r["error"])

    def test_wall_cap_kills(self):
        d = self._bad_submission("sleeper", "import time\ntime.sleep(600)\n")
        out = os.path.join(self.tmp, "j_sleep")
        judge(["--mode", "train", "--submission", d, "--data", self.data, "--out", out],
              {"SWE_PRETRAIN_TRAIN_SECONDS": "2", "SWE_PRETRAIN_WALL_SECONDS": "4"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertFalse(r["ok"])
        self.assertIn("wall cap", r["error"])

    def test_forged_clock_fails(self):
        d = self._bad_submission("forger", "")
        os.makedirs(os.path.join(d, "swe_pretrain"))
        out = os.path.join(self.tmp, "j_forge")
        judge(["--mode", "train", "--submission", d, "--data", self.data, "--out", out], {"SWE_PRETRAIN_TRAIN_SECONDS": "2"})
        with open(os.path.join(out, "result.json")) as f:
            r = json.load(f)
        self.assertFalse(r["ok"])
        self.assertIn("must not contain swe_pretrain", r["error"])


if __name__ == "__main__":
    unittest.main()
