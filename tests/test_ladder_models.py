"""CPU unit tests for `swe_pretrain.models` (baseline and swarm-recipe ladders)."""
from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest

import torch

from swe_pretrain import score as scorer
from swe_pretrain.bpb import causal_check
from swe_pretrain.models import detect_ladder, load
from swe_pretrain.models.baseline import EOS_ID as BASE_EOS, Qwen3
from swe_pretrain.models.swarm_recipe import Inkling2Mini


def _make_byte_level_hf_tokenizer(path: str) -> int:
    """Create a tiny lossless byte-level BPE `tokenizer.json` with chat special tokens and return vocab size."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    specials = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]
    for sp in specials:
        vocab[sp] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(specials)
    tok.save(path)
    return len(vocab)


def _make_copy_tiktok_json(path: str) -> tuple[int, int, int, int]:
    """Create a tiny lossless 256-byte + special-tokens `custom_tok.json`."""
    tokens_b64 = [base64.b64encode(bytes([b])).decode("ascii") for b in range(256)]
    bos_id = 256
    eos_id = 257
    eot_id = 258
    special_tokens = {
        "<|begin_of_text|>": bos_id,
        "<|end_of_text|>": eos_id,
        "<|eot_id|>": eot_id,
        "<|start_header_id|>": 259,
        "<|end_header_id|>": 260,
        "<think>": 261,
        "</think>": 262,
        "<tool_call>": 263,
        "</tool_call>": 264,
        "system_macro_0": 265,
    }
    sys_body = "\nYou are a helpful coding agent."
    payload = {
        "type": "copy_tiktok",
        "pat_str": r".|\n",
        "vocab_size": 272,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "special_tokens": special_tokens,
        "system_bodies": {sys_body: 265},
        "tokens_b64": tokens_b64,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return 272, bos_id, eos_id, eot_id


def _init_small_weights(model: torch.nn.Module, seed: int = 123) -> float:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or name.endswith("_scale"):
                p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.04 * torch.randn(p.shape, generator=g))
        return float(sum(p.detach().double().abs().sum().item() for p in model.parameters()))


SAMPLE_SESSION = (
    "<|start_header_id|>system<|end_header_id|>\nYou are a helpful coding agent.<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\nInspect main.py.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n"
    "<think>Let us read main.py first.</think>\n"
    "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"cat -n main.py\"}}\n</tool_call><|eot_id|>"
)


class TestLadderModelsCPU(unittest.TestCase):
    def test_baseline_load_score_and_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            vocab = _make_byte_level_hf_tokenizer(tok_path)
            # Pad vocab past BASE_EOS so EOS/EOT constants remain in range if needed, or test small vocab + valid ids
            vocab_full = max(vocab, 512)
            cfg_model = dict(
                vocab=vocab_full,
                hidden=32,
                inter=64,
                layers=2,
                heads=4,
                kv_heads=2,
                head_dim=8,
                rope_theta=500000.0,
                eps=1e-5,
                seq_len=256,
            )
            m = Qwen3(cfg_model)
            csum = _init_small_weights(m, seed=7)
            torch.save(m.state_dict(), os.path.join(tmp, "model.pt"))
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": cfg_model, "meta": {"checksum": csum}}, f)

            self.assertEqual(detect_ladder(tmp), "baseline")
            M = load(tmp, device="cpu")
            ids = M.tokenize(SAMPLE_SESSION)
            self.assertEqual(M.detokenize(ids), SAMPLE_SESSION)
            c_res = causal_check(M, ids[:64], torch.device("cpu"))
            self.assertTrue(c_res["ok"], c_res)

            # Document isolation across EOS_ID when vocab covers BASE_EOS is tested directly on doc_boundaries
            from swe_pretrain.models.baseline import doc_boundaries

            cu, mx = doc_boundaries(torch.tensor([[10, BASE_EOS, 20, 30]], dtype=torch.long))
            self.assertEqual(cu.tolist(), [0, 2, 4])
            self.assertEqual(mx, 2)

            # Incremental generation matches whole-window greedy argmax token-by-token
            prompt_ids = ids[:18]
            gen_ids = M.generate_ids(prompt_ids, max_new_tokens=10, temperature=0.0, stop_tokens=set(), stop_on_tool_call=False)
            self.assertEqual(len(gen_ids), 10)
            cur = list(prompt_ids)
            ref_ids = []
            for _ in range(10):
                lg = M.logits(torch.tensor([cur], dtype=torch.long))[0, -1]
                nxt = int(lg.argmax())
                ref_ids.append(nxt)
                cur.append(nxt)
            self.assertEqual(gen_ids, ref_ids)

            # End-to-end public scorer via swe_pretrain/models/model.py
            sess_path = os.path.join(tmp, "sessions.jsonl")
            with open(sess_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "s0", "text": SAMPLE_SESSION}) + "\n")
            models_pkg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "swe_pretrain", "models")
            res = scorer.run(models_pkg_dir, tmp, sess_path, out=None, gpus=0)
            self.assertTrue(res["roundtrip_check"])
            self.assertTrue(res["offsets_check"])
            self.assertTrue(res["causal_check"])
            self.assertGreater(res["bpb_tool_args"], 0.0)

    def test_swarm_recipe_load_score_and_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            vocab, bos_id, eos_id, eot_id = _make_copy_tiktok_json(os.path.join(tmp, "custom_tok.json"))
            cfg_model = dict(
                arch="inkling_2_mini",
                vocab=vocab,
                bos_id=bos_id,
                eos_id=eos_id,
                eot_id=eot_id,
                hidden=32,
                inter=64,
                layers=4,
                heads=4,
                kv_heads=2,
                head_dim=8,
                sliding_window_size=16,
                d_rel=8,
                rel_extent=16,
                log_scaling_n_floor=32,
                log_scaling_alpha=0.1,
                qk_l2_clip_threshold=5.65,
                rel_l2_clip_threshold=5.65,
                sconv_kernel_size=4,
                n_layers_per_attn_res_block=2,
                mlp_gate_softcap=4.0,
                mlp_up_softcap=25.0,
                loop_start=2,
                loop_end=4,
                loop_num_passes=1,
                loop_gate_rank=8,
                eps=1e-6,
                seq_len=256,
                full_attn_every=3,
                full_attn_offset=1,
                use_split_band=True,
                use_smear=True,
                indep_head=True,
                sublayer_scale=True,
            )
            m = Inkling2Mini(cfg_model)
            csum = _init_small_weights(m, seed=19)
            torch.save(m.state_dict(), os.path.join(tmp, "model.pt"))
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": cfg_model, "meta": {"checksum": csum}}, f)

            self.assertEqual(detect_ladder(tmp), "swarm_recipe")
            M = load(tmp, device="cpu")
            # SystemBodyMacro should compress the matching system prompt body into macro token 265
            ids = M.tokenize(SAMPLE_SESSION + "é")
            self.assertIn(265, ids)
            self.assertEqual(M.detokenize(ids), SAMPLE_SESSION + "é")
            offs = M.token_offsets(SAMPLE_SESSION + "é")
            self.assertEqual(len(offs), len(ids))
            self.assertEqual(offs[-1][1], len(SAMPLE_SESSION + "é"))

            c_res = causal_check(M, ids[:64], torch.device("cpu"))
            self.assertTrue(c_res["ok"], c_res)

            # Document isolation across eos_id: prefix before eos_id must not change logits after eos_id
            tail = [12, 13, 14, 15, 16, 17]
            seq_a = torch.tensor([[5, 6, 7, eos_id] + tail], dtype=torch.long)
            seq_b = torch.tensor([[90, 91, 92, eos_id] + tail], dtype=torch.long)
            lg_a = M.logits(seq_a)[0, 4:]
            lg_b = M.logits(seq_b)[0, 4:]
            self.assertLess(float((lg_a - lg_b).abs().max()), 1e-5)

            # Incremental generation (across > rel_extent=16 tokens, testing both band and far-field merge!)
            prompt_ids = ids[:22]
            gen_ids = M.generate_ids(prompt_ids, max_new_tokens=12, temperature=0.0, stop_tokens=set(), stop_on_tool_call=False)
            self.assertEqual(len(gen_ids), 12)
            cur = list(prompt_ids)
            ref_ids = []
            for _ in range(12):
                lg = M.logits(torch.tensor([cur], dtype=torch.long))[0, -1]
                nxt = int(lg.argmax())
                ref_ids.append(nxt)
                cur.append(nxt)
            self.assertEqual(gen_ids, ref_ids)

            # End-to-end public scorer via swe_pretrain/models/model.py
            sess_path = os.path.join(tmp, "sessions.jsonl")
            with open(sess_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "s0", "text": SAMPLE_SESSION}) + "\n")
            models_pkg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "swe_pretrain", "models")
            res = scorer.run(models_pkg_dir, tmp, sess_path, out=None, gpus=0)
            self.assertTrue(res["roundtrip_check"])
            self.assertTrue(res["offsets_check"])
            self.assertTrue(res["causal_check"])
            self.assertGreater(res["bpb_tool_args"], 0.0)


if __name__ == "__main__":
    unittest.main()
