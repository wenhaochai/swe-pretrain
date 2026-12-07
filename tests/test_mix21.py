"""Synthetic CPU unit tests for the 21-source SWE-PreTrain data pipeline.

Covers:
  - `data/mix_sources.json` schema, licences, and `download_mix.py` source resolution / mocked downloads
  - `data/convert.py` (`flash` + `pro` + Scale-SWE metadata) and `build_splits.py` vs `build_splits_fast.py`
    parity for both `--preset dev` and `--preset final`
  - `data/build_extra.py` decontamination rules for `a`, `b1`..`b5`, `c1`..`c12`, and `d1`..`d2`
  - `data/build_mix.py` main-line ordering, manifest SHA-256 digests, and `--tokenize` output
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA_DIR = os.path.join(REPO, "data")
for p in (REPO, DATA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_extra  # noqa: E402
import build_mix  # noqa: E402
import build_splits  # noqa: E402
import download_mix  # noqa: E402


EXPECTED_ORDER = [
    "train", "a",
    "b1", "b2", "b3", "b4", "b5",
    "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12",
    "d1", "d2",
]


def make_synthetic_tokenizer(dst_path: str) -> str:
    """Write a minimal byte-level BPE tokenizer with <|begin_of_text|>=128000 and <|end_of_text|>=128001."""
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    alphabet = ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    for i in range(len(alphabet), 128000):
        vocab[f"<pad_{i}>"] = i
    vocab["<|begin_of_text|>"] = 128000
    vocab["<|end_of_text|>"] = 128001
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.add_special_tokens([
        AddedToken("<|begin_of_text|>", special=True),
        AddedToken("<|end_of_text|>", special=True),
    ])
    tok.save(dst_path)
    return dst_path


def make_messages(user_text, thinking, reply, cmd_str, tool_out="ok"):
    asst_content = (f"<think>{thinking}</think>\n{reply}" if thinking else reply)
    return [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": user_text},
        {
            "role": "assistant",
            "content": asst_content,
            "tool_calls": [
                {"function": {"name": "execute_bash", "arguments": json.dumps({"command": cmd_str})}}
            ],
        },
        {"role": "tool", "content": tool_out},
    ]


def write_openhands_parquet(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tools_json = json.dumps([{"type": "function", "function": {"name": "execute_bash"}}])
    records = []
    for r in rows:
        records.append({
            "trajectory_id": r["trajectory_id"],
            "instance_id": r["instance_id"],
            "repo": r.get("repo"),
            "language": r.get("language", "python"),
            "license": r.get("license", "MIT"),
            "resolved": r.get("resolved", 1),
            "metadata": json.dumps({"category": "bugfix"}),
            "messages": json.dumps(r["messages"]),
            "tools": r.get("tools", tools_json),
        })
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path)


class MixSpecAndDownloadTests(unittest.TestCase):
    def test_mix_sources_schema_and_order(self):
        spec = download_mix.load_mix_spec()
        names = [s["source"] for s in spec["sources"]]
        self.assertEqual(names, EXPECTED_ORDER)
        for i, entry in enumerate(spec["sources"], 1):
            self.assertEqual(entry["order"], i)
            for key in ("dataset_id", "revision", "path_patterns", "harness", "model", "license", "converter"):
                self.assertTrue(entry.get(key), (entry["source"], key))
        self.assertTrue(os.path.isfile(os.path.join(REPO, "LICENSES", "OpenMDW-1.1.txt")))

    def test_resolve_source_names_and_mocked_download(self):
        spec = download_mix.load_mix_spec()
        self.assertEqual(download_mix.resolve_source_names(spec, "b"), ["b1", "b2", "b3", "b4", "b5"])
        self.assertEqual(download_mix.resolve_source_names(spec, "d,a,d1"), ["d1", "d2", "a"])
        with self.assertRaises(ValueError):
            download_mix.resolve_source_names(spec, "nonexistent")

        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_snapshot(repo_id, repo_type, revision, local_dir, allow_patterns, max_workers=8):
                os.makedirs(local_dir, exist_ok=True)
                calls.append((repo_id, repo_type, revision, tuple(allow_patterns)))
                return local_dir

            def fake_file_dl(repo_id, repo_type, revision, filename, local_dir):
                dst = os.path.join(local_dir, filename)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(b"parquet-bytes")
                return dst

            with mock.patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot):
                download_mix.download_selected(
                    raw_dir=os.path.join(tmp, "raw"),
                    sources="a,d1",
                    tokenizer_dir=os.path.join(tmp, "tok"),
                )
            repo_ids = [c[0] for c in calls]
            self.assertIn("AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k", repo_ids)
            self.assertIn("AweAI-Team/Scale-SWE", repo_ids)
            self.assertIn("nvidia/Nemotron-SFT-Agentic-v4", repo_ids)
            self.assertIn("marin-community/marin-tokenizer", repo_ids)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "raw", "nemotron_sft_agentic_v4", "LICENSE.OpenMDW-1.1")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "tok", "LICENSE")))

            with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_file_dl):
                paths = download_mix.download_selected(
                    raw_dir=os.path.join(tmp, "raw2"),
                    sources="b4",
                    single_file="data/openhands/qwen38_27b/scale-swe/train-00005-of-00006.parquet",
                )
            self.assertEqual(len(paths), 1)
            self.assertTrue(os.path.isfile(paths[0]))


class ConvertAndSplitsParityTests(unittest.TestCase):
    def test_convert_and_splits_dev_and_final_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = make_synthetic_tokenizer(os.path.join(tmp, "tokenizer.json"))
            raw_dir = os.path.join(tmp, "raw")

            # Build 20 Flash repos and 25 Pro repos (5 shared with Flash, 20 disjoint -> eligible for final eval)
            flash_rows = []
            for i in range(20):
                repo = f"orgf/repof{i}"
                flash_rows.append({
                    "trajectory_id": f"fl_{i}_a",
                    "instance_id": f"orgf_repof{i}_pr1",
                    "repo": repo,
                    "resolved": 1,
                    "messages": make_messages(f"Fix issue {i}", f"plan {i}", f"done {i}", f"pytest test_{i}.py"),
                })
                # Add a duplicate resolved run + an unresolved run to exercise eval deduplication & failure drop
                flash_rows.append({
                    "trajectory_id": f"fl_{i}_dup",
                    "instance_id": f"orgf_repof{i}_pr1",
                    "repo": repo,
                    "resolved": 1,
                    "messages": make_messages(f"Fix issue {i}", f"plan2 {i}", f"done2 {i}", f"pytest test_{i}.py -q"),
                })
                flash_rows.append({
                    "trajectory_id": f"fl_{i}_fail",
                    "instance_id": f"orgf_repof{i}_pr2",
                    "repo": repo,
                    "resolved": 0,
                    "messages": make_messages(f"Other {i}", f"planf {i}", f"fail {i}", "exit 1"),
                })
            # Malformed DSML & stray think rows (should be dropped)
            flash_rows.append({
                "trajectory_id": "fl_bad_dsml",
                "instance_id": "orgf_repof0_pr9",
                "repo": "orgf/repof0",
                "resolved": 1,
                "messages": make_messages("u", "t", f"bad {chr(0xFF5C)}DSML{chr(0xFF5C)} leak", "ls"),
            })
            write_openhands_parquet(
                os.path.join(raw_dir, "open_swe_traces", "data", "openhands", "deepseek_v4_flash_0731", "scale-swe", "0000.parquet"),
                flash_rows,
            )

            meta_dir = os.path.join(raw_dir, "scale_swe")
            os.makedirs(meta_dir, exist_ok=True)
            pro_dir = os.path.join(raw_dir, "scale_swe_distilled_pro")
            os.makedirs(pro_dir, exist_ok=True)

            with open(os.path.join(meta_dir, "processed_to_upload.jsonl"), "w", encoding="utf-8") as mf, \
                    open(os.path.join(pro_dir, "pro_sft.jsonl"), "w", encoding="utf-8") as pf:
                for j in range(25):
                    if j < 5:
                        iid = f"orgf_repof{j}_pr1"
                    else:
                        iid = f"orgp_repop{j}_pr1"
                        mf.write(json.dumps({"instance_id": iid, "user": "orgp", "repo": f"repop{j}"}) + "\n")
                    msgs = make_messages(f"Task {j}", f"pro think {j}", f"pro reply {j}", f"pytest pro_{j}.py")
                    pf.write(json.dumps({
                        "id": f"p_{j}",
                        "system": msgs[0]["content"],
                        "messages": msgs[1:],
                        "tools": [{"type": "function", "function": {"name": "execute_bash"}}],
                        "extra_info": {"instance_id": iid, "success": True, "finish_reason": "stop"},
                    }) + "\n")

            work_dir = os.path.join(tmp, "work")
            subprocess.check_call([
                sys.executable, "-B", os.path.join(DATA_DIR, "convert.py"),
                "--source", "both", "--raw-dir", raw_dir, "--out-dir", work_dir, "--workers", "2",
            ])

            for preset, dev_frac in (("dev", "0.2"), ("final", "0.15")):
                ref_out = os.path.join(tmp, f"{preset}_ref")
                fast_out = os.path.join(tmp, f"{preset}_fast")
                base_cmd = [
                    "--preset", preset, "--work-dir", work_dir, "--tokenizer", tok_path,
                    "--dev-frac", dev_frac, "--workers", "2",
                ]
                subprocess.check_call([sys.executable, "-B", os.path.join(DATA_DIR, "build_splits.py"), *base_cmd, "--out", ref_out])
                subprocess.check_call([sys.executable, "-B", os.path.join(DATA_DIR, "build_splits_fast.py"), *base_cmd, "--out", fast_out])

                splits = ("train", "dev", "heldout") if preset == "final" else ("train", "dev")
                split_repos = {}
                for sp in splits:
                    with gzip.open(os.path.join(ref_out, sp, "sessions.jsonl.gz"), "rt", encoding="utf-8") as f1, \
                            gzip.open(os.path.join(fast_out, sp, "sessions.jsonl.gz"), "rt", encoding="utf-8") as f2:
                        l1, l2 = f1.readlines(), f2.readlines()
                    self.assertEqual(l1, l2, (preset, sp))
                    split_repos[sp] = {json.loads(x)["repo_key"] for x in l1}
                    if sp != "heldout":
                        np.testing.assert_array_equal(
                            np.fromfile(os.path.join(ref_out, sp, "tokens.bin"), dtype=np.uint32),
                            np.fromfile(os.path.join(fast_out, sp, "tokens.bin"), dtype=np.uint32),
                        )
                        np.testing.assert_array_equal(
                            np.load(os.path.join(ref_out, sp, "offsets.npy")),
                            np.load(os.path.join(fast_out, sp, "offsets.npy")),
                        )

                self.assertFalse(split_repos["train"] & split_repos["dev"])
                if preset == "final":
                    self.assertFalse(split_repos["train"] & split_repos["heldout"])
                    self.assertFalse(split_repos["dev"] & split_repos["heldout"])
                    flash_rks = {f"orgf_repof{k}" for k in range(5)}
                    self.assertFalse((split_repos["dev"] | split_repos["heldout"]) & flash_rks)


class ExtraSourcesAndMixTests(unittest.TestCase):
    def test_extra_filters_and_mix_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = make_synthetic_tokenizer(os.path.join(tmp, "tokenizer.json"))
            dev_dir = os.path.join(tmp, "dev_data")
            final_dir = os.path.join(tmp, "final_data")
            raw_dir = os.path.join(tmp, "raw")
            work_dir = os.path.join(tmp, "work_extra")
            extra_out = os.path.join(tmp, "extra_out")

            # Long distinctive strings (>= 220 ASCII chars >= 128 + 64 - 1 = 191, guaranteeing stride-64 coverage)
            eval_secret_text = "EVAL_UNIQUE_ASSISTANT_WINDOW_" + ("Z" * 200)
            boilerplate_text = "SHARED_AGENT_BOILERPLATE_WINDOW_" + ("B" * 200)
            eval_secret_arg = "pytest tests/eval_secret_argument_leaf_" + ("A" * 60)
            exempt_train_arg = "pytest tests/common_train_exempt_argument_" + ("T" * 60)

            def write_split(root, sp, traces_list):
                sdir = os.path.join(root, sp)
                os.makedirs(sdir, exist_ok=True)
                tok_chunks = []
                lens = []
                from tokenizers import Tokenizer

                tk = Tokenizer.from_file(tok_path)
                with gzip.open(os.path.join(sdir, "traces.jsonl.gz"), "wt", encoding="utf-8") as ft, \
                        gzip.open(os.path.join(sdir, "sessions.jsonl.gz"), "wt", encoding="utf-8") as fs:
                    for tr in traces_list:
                        text = build_splits.render(tr)
                        ft.write(json.dumps(tr) + "\n")
                        fs.write(json.dumps({
                            "id": tr["id"],
                            "repo_key": tr["repo_key"],
                            "repo": tr.get("repo"),
                            "instance_id": tr["instance_id"],
                            "language": tr.get("language", "python"),
                            "resolved": tr.get("resolved", 1),
                            "text": text,
                        }) + "\n")
                        if sp != "heldout":
                            ids = tk.encode(text, add_special_tokens=False).ids
                            if not ids or ids[0] != build_splits.BOS:
                                ids = [build_splits.BOS] + ids
                            arr = np.asarray(ids + [build_splits.EOS], dtype=np.uint32)
                            tok_chunks.append(arr)
                            lens.append(len(arr))
                if sp != "heldout":
                    with open(os.path.join(sdir, "tokens.bin"), "wb") as fb:
                        for arr in tok_chunks:
                            fb.write(arr.tobytes())
                    arr_l = np.asarray(lens, dtype=np.int64)
                    ends = np.cumsum(arr_l)
                    off = np.stack([ends - arr_l, ends], axis=1) if len(arr_l) else np.empty((0, 2), dtype=np.int64)
                    np.save(os.path.join(sdir, "offsets.npy"), off)

            def norm_trace(tid, repo, iid, thinking, reply, cmd, resolved=1):
                _, ms = build_extra.norm_messages(make_messages("Issue", thinking, reply, cmd))
                return {
                    "id": tid,
                    "model": "test",
                    "repo": repo,
                    "repo_key": repo.replace("/", "_").lower(),
                    "instance_id": iid,
                    "language": "python",
                    "resolved": resolved,
                    "system": "You are a helpful coding assistant.",
                    "messages": ms,
                }

            # Eval splits contain eval_secret_text, boilerplate_text, eval_secret_arg, and exempt_train_arg
            write_split(dev_dir, "dev", [
                norm_trace("flash/ev1", "evalorg/evalrepo", "evalorg_evalrepo_pr1", boilerplate_text, eval_secret_text, eval_secret_arg),
            ])
            write_split(final_dir, "dev", [
                norm_trace("pro/ev2", "proorg/proeval", "proorg_proeval_pr2", "short", "reply", exempt_train_arg),
            ])
            write_split(final_dir, "heldout", [
                norm_trace("pro/ev3", "heldorg/heldrepo", "heldorg_heldrepo_pr3", "short", "reply", "echo hi"),
            ])
            # Public Flash train contains boilerplate_text and exempt_train_arg -> exempts them for c/d!
            write_split(dev_dir, "train", [
                norm_trace("flash/tr1", "cleanorg/clean0", "cleanorg_clean0_pr1", boilerplate_text, "clean", exempt_train_arg),
            ])

            # Final train candidates for source `a`:
            # - 5 distinct repos sharing `boilerplate_text` -> KEPT (>= 5 repos)
            # - 1 repo with `eval_secret_text` -> DROPPED (< 5 repos)
            # - 1 repo with `eval_secret_arg` -> DROPPED (exact arg)
            # - 1 repo matching eval repo_key -> DROPPED (eval repo)
            # - 1 repo in overlap drop list -> DROPPED (post-inspection)
            drop_target_old_id = "pro/drop_me"
            drop_target_nid = "x/" + hashlib.sha1(drop_target_old_id.encode()).hexdigest()[:16]
            a_traces = [
                norm_trace(f"pro/keep_{k}", f"aorg/arepo{k}", f"aorg_arepo{k}_pr1", boilerplate_text, "ok", f"pytest k{k}.py")
                for k in range(5)
            ] + [
                norm_trace("pro/leak_win", "aorg/aleakw", "aorg_aleakw_pr1", "ok", eval_secret_text, "ls"),
                norm_trace("pro/leak_arg", "aorg/aleaka", "aorg_aleaka_pr1", "ok", "ok", eval_secret_arg),
                norm_trace("pro/leak_repo", "evalorg/evalrepo", "evalorg_evalrepo_pr99", "ok", "ok", "ls"),
                norm_trace(drop_target_old_id, "aorg/adrop", "aorg_adrop_pr1", "ok", "ok", "ls"),
            ]
            write_split(final_dir, "train", a_traces)

            # Source b2 (`qwen35_122b`): test resolved=-1 -> None, bare repo name drop (`forkorg/evalrepo`),
            # boilerplate across >=5 repos kept, rare window (<5 repos) dropped
            b2_rows = [
                {
                    "trajectory_id": f"b2_keep_{k}",
                    "instance_id": f"borg_brepo{k}_pr1",
                    "repo": f"borg/brepo{k}",
                    "resolved": -1 if k == 0 else 1,
                    "messages": make_messages("u", boilerplate_text, "ok", f"ls {k}"),
                }
                for k in range(5)
            ] + [
                {
                    "trajectory_id": "b2_fork_eval",
                    "instance_id": "forkorg_evalrepo_pr5",
                    "repo": "forkorg/evalrepo",
                    "resolved": 1,
                    "messages": make_messages("u", "t", "ok", "ls"),
                },
                {
                    "trajectory_id": "b2_rare_leak",
                    "instance_id": "borg_brare_pr1",
                    "repo": "borg/brare",
                    "resolved": 1,
                    "messages": make_messages("u", "t", eval_secret_text, "ls"),
                },
            ]
            write_openhands_parquet(
                os.path.join(raw_dir, "open_swe_traces", "data", "openhands", "qwen35_122b", "scale-swe", "0000.parquet"),
                b2_rows,
            )

            # Source c1 (`claudecode/qwen38_27b`): test tools_block rendering, exempt_train_arg kept,
            # eval_secret_text dropped, renamed eval repo suffix (`otherowner_proeval`) dropped
            c1_rows = [
                {
                    "trajectory_id": "c1_keep",
                    "instance_id": "corg_crepo_pr1",
                    "repo": "corg/crepo",
                    "resolved": 1,
                    "messages": make_messages("u", boilerplate_text, "ok", exempt_train_arg),
                },
                {
                    "trajectory_id": "c1_renamed_eval",
                    "instance_id": "otherowner_proeval_pr9",
                    "repo": "otherowner/proeval",
                    "resolved": 1,
                    "messages": make_messages("u", "t", "ok", "ls"),
                },
                {
                    "trajectory_id": "c1_leak_win",
                    "instance_id": "corg_cleak_pr1",
                    "repo": "corg/cleak",
                    "resolved": 1,
                    "messages": make_messages("u", "t", eval_secret_text, "ls"),
                },
            ]
            write_openhands_parquet(
                os.path.join(raw_dir, "open_swe_traces", "data", "claudecode", "qwen38_27b", "scale-swe", "0000.parquet"),
                c1_rows,
            )

            # Source d1 (`tool_calling.jsonl`)
            nem_data_dir = os.path.join(raw_dir, "nemotron_sft_agentic_v4", "data")
            os.makedirs(nem_data_dir, exist_ok=True)
            with open(os.path.join(nem_data_dir, "tool_calling.jsonl"), "w", encoding="utf-8") as nf:
                nf.write(json.dumps({
                    "uuid": "nem-keep-1",
                    "tools": [{"type": "function", "function": {"name": "search"}}],
                    "messages": make_messages("query", "reasoning", "answer", "echo clean"),
                }) + "\n")
                nf.write(json.dumps({
                    "uuid": "nem-leak-1",
                    "tools": [{"type": "function", "function": {"name": "search"}}],
                    "messages": make_messages("query", "reasoning", eval_secret_text, "echo bad"),
                }) + "\n")

            drops = {"a": {drop_target_nid}}
            st_a = build_extra.build_source_a(
                dev_dir=dev_dir, final_dir=final_dir, out_dir=extra_out,
                work_dir=work_dir, drops=drops, tokenizer_path=tok_path, workers=2,
            )
            self.assertEqual(st_a["sessions"], 5)

            st_b = build_extra.build_sources_b(
                selected_b=["b2"], raw_dir=raw_dir, dev_dir=dev_dir, final_dir=final_dir,
                out_dir=extra_out, work_dir=work_dir, drops=drops, tokenizer_path=tok_path, workers=2,
            )
            self.assertEqual(st_b["b2"]["sessions"], 5)
            self.assertEqual(st_b["b2"]["resolved"], 4)
            self.assertEqual(st_b["b2"]["resolved_unknown"], 1)
            with gzip.open(os.path.join(extra_out, "b2", "sessions.jsonl.gz"), "rt", encoding="utf-8") as f:
                b2_recs = [json.loads(x) for x in f]
            self.assertIsNone(b2_recs[0]["resolved"])

            st_cd = build_extra.build_sources_cd(
                selected_cd=["c1", "d1"], raw_dir=raw_dir, dev_dir=dev_dir, final_dir=final_dir,
                out_dir=extra_out, work_dir=work_dir, drops=drops, tokenizer_path=tok_path, workers=2,
            )
            self.assertEqual(st_cd["c1"]["sessions"], 1)
            self.assertEqual(st_cd["d1"]["sessions"], 1)
            self.assertTrue(os.path.isfile(os.path.join(extra_out, "d1", "LICENSE.OpenMDW-1.1")))
            with gzip.open(os.path.join(extra_out, "c1", "sessions.jsonl.gz"), "rt", encoding="utf-8") as f:
                c1_rec = json.loads(f.readline())
            self.assertIn("<tools>", c1_rec["text"])

            # Assemble combined mix with scrambled CLI order -> verify canonical main-line order + tokenization
            mix_dir = os.path.join(tmp, "mix_train")
            manifest = build_mix.build_mix(
                out_dir=mix_dir,
                train_dir=os.path.join(dev_dir, "train"),
                extra_dir=extra_out,
                sources="d1,b2,train,c1,a",
                tokenize=True,
                tokenizer_path=tok_path,
                workers=2,
            )
            self.assertEqual(manifest["order"], ["train", "a", "b2", "c1", "d1"])
            self.assertEqual(manifest["sessions"], 1 + 5 + 5 + 1 + 1)
            self.assertTrue(os.path.isfile(os.path.join(mix_dir, "LICENSE.OpenMDW-1.1")))

            toks = np.fromfile(os.path.join(mix_dir, "tokens.bin"), dtype=np.uint32)
            offs = np.load(os.path.join(mix_dir, "offsets.npy"))
            self.assertEqual(offs.shape, (13, 2))
            self.assertEqual(int(offs[-1, 1]), len(toks))
            self.assertTrue((toks[offs[:, 0]] == build_splits.BOS).all())
            self.assertTrue((toks[offs[:, 1] - 1] == build_splits.EOS).all())

            # Recompute tokens from text and verify byte-identical tokens.bin
            mix_dir2 = os.path.join(tmp, "mix_train_recomp")
            build_mix.build_mix(
                out_dir=mix_dir2,
                train_dir=os.path.join(dev_dir, "train"),
                extra_dir=extra_out,
                sources="train,a,b2,c1,d1",
                tokenize=True,
                tokenizer_path=tok_path,
                recompute_tokens=True,
                workers=2,
            )
            np.testing.assert_array_equal(toks, np.fromfile(os.path.join(mix_dir2, "tokens.bin"), dtype=np.uint32))
            np.testing.assert_array_equal(offs, np.load(os.path.join(mix_dir2, "offsets.npy")))


if __name__ == "__main__":
    unittest.main()
