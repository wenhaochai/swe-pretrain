"""Unit tests for public SWE-PreTrain held-out scoring (swe_pretrain.score + data/build_splits.py:render)."""
import gzip
import json
import math
import os
import sys
import tempfile
import unittest

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

torch.set_num_threads(2)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
for _p in (REPO_ROOT, DATA_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_splits import render  # noqa: E402
from swe_pretrain.score import (  # noqa: E402
    aggregate,
    assistant_spans,
    model_output_mask,
    span_bytes,
    tool_args_spans,
    tool_call_spans,
    worker,
)


def build_test_bpe_tokenizer():
    """Construct a deterministic offline ByteLevel BPE tokenizer with chat control special tokens.
    Every UTF-8 byte maps to its GPT-2/Llama-3 byte-level alphabet character, so arbitrary Unicode text
    roundtrips losslessly and multi-byte emojis split across 4 byte-level tokens sharing character offsets."""
    vocab_chars = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: idx for idx, ch in enumerate(vocab_chars)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    specials = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]
    tok.add_special_tokens([AddedToken(s, special=True) for s in specials])
    return tok


def encode_with_offsets(tok, text):
    enc = tok.encode(text, add_special_tokens=False)
    offsets = np.asarray(enc.offsets, dtype=np.int64).reshape(-1, 2)
    return enc.ids, enc.tokens, offsets


def make_multi_turn_record():
    """Synthetic multi-turn session covering system, user, tool, thinking/no-thinking, 0/1/3 tool calls, and unicode."""
    return {
        "system": "You are a coding agent. Handle UTF-8: café, αβγ, \u4e2d\u6587, \U0001f527.",
        "messages": [
            {
                "role": "user",
                "content": "Fix bug in parser \U0001f389 and check <think>decoy</think> plus <tool_call>decoy</tool_call>.",
            },
            # Turn 1: thinking + unicode reply + 1 tool call
            {
                "role": "assistant",
                "thinking": "Let me inspect the repo \U0001f914\nChecking unicode paths: \u65e5\u672c\u8a9e & résumé.",
                "content": "Inspecting files \u4e16\u754c \U0001f680:",
                "tool_calls": [
                    {"name": "bash", "arguments": json.dumps({"cmd": "ls -la src/ αβγ"}, ensure_ascii=False)},
                ],
            },
            {
                "role": "tool",
                "content": "total 8\n<think>tool output think</think>\n<tool_call>not a real call</tool_call>\nαβγ.py\n",
            },
            # Turn 2: NO thinking + unicode reply + 3 tool calls
            {
                "role": "assistant",
                "content": "Running three checks \U0001f9ea:",
                "tool_calls": [
                    {"name": "read_file", "arguments": json.dumps({"path": "src/αβγ.py", "line": 1}, ensure_ascii=False)},
                    {"name": "grep", "arguments": json.dumps({"pattern": "café", "dir": "src"}, ensure_ascii=False)},
                    {"name": "bash", "arguments": json.dumps({"cmd": "pytest -q -k '\u6d4b\u8bd5'"}, ensure_ascii=False)},
                ],
            },
            {"role": "tool", "content": "def f(): return 'café'\n"},
            {"role": "tool", "content": "src/αβγ.py:1:def f(): return 'café'\n"},
            {"role": "tool", "content": "1 passed ✅\n"},
            # Turn 3: thinking + reply + 0 tool calls
            {
                "role": "assistant",
                "thinking": "All three checks succeeded \U0001f3af.",
                "content": "Everything passes! Résumé: 100% \u5b8c\u4e86 ✅",
            },
            {"role": "user", "content": "Give a one-line summary without thinking."},
            # Turn 4: NO thinking + reply + 0 tool calls
            {
                "role": "assistant",
                "content": "Parser handles UTF-8 (café, \u4e2d\u6587, \U0001f389) cleanly.",
            },
        ],
    }


class TestSpansAndBytes(unittest.TestCase):
    def test_multi_turn_spans_exclude_non_assistant_and_thinking(self):
        r = make_multi_turn_record()
        text = render(r)
        spans = assistant_spans(text)
        tcs = tool_call_spans(text, spans)
        ags = tool_args_spans(text, tcs)

        self.assertEqual(len(spans), 4)
        scored_pieces = [text[a:b] for a, b in spans]

        arg1 = '{"cmd": "ls -la src/ αβγ"}'
        arg2_0 = '{"path": "src/αβγ.py", "line": 1}'
        arg2_1 = '{"pattern": "café", "dir": "src"}'
        arg2_2 = '{"cmd": "pytest -q -k \'\u6d4b\u8bd5\'"}'

        tc1 = f'<tool_call>\n{{"name": "bash", "arguments": {arg1}}}\n</tool_call>'
        tc2_0 = f'<tool_call>\n{{"name": "read_file", "arguments": {arg2_0}}}\n</tool_call>'
        tc2_1 = f'<tool_call>\n{{"name": "grep", "arguments": {arg2_1}}}\n</tool_call>'
        tc2_2 = f'<tool_call>\n{{"name": "bash", "arguments": {arg2_2}}}\n</tool_call>'

        self.assertEqual(scored_pieces[0], f"Inspecting files \u4e16\u754c \U0001f680:\n{tc1}<|eot_id|>")
        self.assertEqual(scored_pieces[1], f"Running three checks \U0001f9ea:\n{tc2_0}\n{tc2_1}\n{tc2_2}<|eot_id|>")
        self.assertEqual(scored_pieces[2], "Everything passes! Résumé: 100% \u5b8c\u4e86 ✅<|eot_id|>")
        self.assertEqual(scored_pieces[3], "Parser handles UTF-8 (café, \u4e2d\u6587, \U0001f389) cleanly.<|eot_id|>")

        joined_scored = "".join(scored_pieces)
        for forbidden in ("<think>", "</think>", "inspect the repo", "All three checks succeeded",
                          "You are a coding agent", "decoy", "not a real call", "<tool_response>"):
            self.assertNotIn(forbidden, joined_scored)

        for piece in scored_pieces:
            self.assertTrue(piece.endswith("<|eot_id|>"))

        self.assertEqual([text[a:b] for a, b in tcs], [tc1, tc2_0, tc2_1, tc2_2])
        self.assertEqual([text[a:b] for a, b in ags], [arg1, arg2_0, arg2_1, arg2_2])

        total_bytes = span_bytes(text, spans)
        tool_bytes = span_bytes(text, tcs)
        args_bytes = span_bytes(text, ags)
        reply_strings = [
            "Inspecting files \u4e16\u754c \U0001f680:\n" + "<|eot_id|>",
            "Running three checks \U0001f9ea:\n\n\n" + "<|eot_id|>",
            "Everything passes! Résumé: 100% \u5b8c\u4e86 ✅<|eot_id|>",
            "Parser handles UTF-8 (café, \u4e2d\u6587, \U0001f389) cleanly.<|eot_id|>",
        ]
        expected_reply_bytes = sum(len(s.encode("utf-8")) for s in reply_strings)
        expected_tool_bytes = sum(len(s.encode("utf-8")) for s in (tc1, tc2_0, tc2_1, tc2_2))
        expected_args_bytes = sum(len(s.encode("utf-8")) for s in (arg1, arg2_0, arg2_1, arg2_2))
        self.assertEqual(tool_bytes, expected_tool_bytes)
        self.assertEqual(args_bytes, expected_args_bytes)
        self.assertEqual(total_bytes - tool_bytes, expected_reply_bytes)
        self.assertGreater(total_bytes, sum(b - a for a, b in spans))
        self.assertGreater(args_bytes, sum(b - a for a, b in ags))

    def test_assistant_turn_variants(self):
        cases = [
            (
                {"role": "assistant", "thinking": "Plan step", "tool_calls": [{"name": "sh", "arguments": "{}"}]},
                '<tool_call>\n{"name": "sh", "arguments": {}}\n</tool_call><|eot_id|>',
                ['<tool_call>\n{"name": "sh", "arguments": {}}\n</tool_call>'],
                ["{}"],
            ),
            (
                {"role": "assistant", "tool_calls": [{"name": "sh", "arguments": "{}"}]},
                '<tool_call>\n{"name": "sh", "arguments": {}}\n</tool_call><|eot_id|>',
                ['<tool_call>\n{"name": "sh", "arguments": {}}\n</tool_call>'],
                ["{}"],
            ),
            (
                {"role": "assistant", "thinking": "Silent thought \U0001f914"},
                "<|eot_id|>",
                [],
                [],
            ),
            (
                {"role": "assistant", "content": ""},
                "<|eot_id|>",
                [],
                [],
            ),
        ]
        for msg, expected_scored, expected_tcs, expected_ags in cases:
            with self.subTest(msg=msg):
                text = render({"system": "sys", "messages": [{"role": "user", "content": "u"}, msg]})
                spans = assistant_spans(text)
                tcs = tool_call_spans(text, spans)
                ags = tool_args_spans(text, tcs)
                self.assertEqual([text[a:b] for a, b in spans], [expected_scored])
                self.assertEqual([text[a:b] for a, b in tcs], expected_tcs)
                self.assertEqual([text[a:b] for a, b in ags], expected_ags)

    def test_session_without_assistant_turns_scores_nothing(self):
        r = {
            "system": "System prompt",
            "messages": [
                {"role": "user", "content": "User prompt <tool_call>x</tool_call>"},
                {"role": "tool", "content": "Tool output <think>y</think>"},
            ],
        }
        text = render(r)
        spans = assistant_spans(text)
        self.assertEqual(spans, [])
        self.assertEqual(tool_call_spans(text, spans), [])
        self.assertEqual(span_bytes(text, spans), 0)


class TestModelOutputMaskWithBPETokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = build_test_bpe_tokenizer()

    def test_exact_character_offsets_on_multi_turn_unicode_session(self):
        r = make_multi_turn_record()
        text = render(r)
        ids, tokens, offsets = encode_with_offsets(self.tok, text)
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=False), text)

        spans = assistant_spans(text)
        tcs = tool_call_spans(text, spans)
        ags = tool_args_spans(text, tcs)
        mo = model_output_mask(text, offsets, spans)
        mt = mo & model_output_mask(text, offsets, tcs)
        ma = mt & model_output_mask(text, offsets, ags)

        self.assertEqual(mo.shape, (len(ids),))
        self.assertFalse(np.any(mt & ~mo))
        self.assertFalse(np.any(ma & ~mt))

        for idx, (o0, o1) in enumerate(offsets):
            self.assertGreater(o1, o0)
            last_char = o1 - 1
            in_asst = any(a <= last_char < b for a, b in spans)
            in_tool = any(a <= last_char < b for a, b in tcs)
            in_args = any(a <= last_char < b for a, b in ags)
            self.assertEqual(bool(mo[idx]), in_asst, f"token {idx} {tokens[idx]!r} ({o0},{o1}) mismatch on mo")
            self.assertEqual(bool(mt[idx]), in_asst and in_tool)
            self.assertEqual(bool(ma[idx]), in_asst and in_tool and in_args)

        eot_id = self.tok.token_to_id("<|eot_id|>")
        ids_arr = np.asarray(ids)
        self.assertEqual(int((ids_arr == eot_id).sum()), 11)
        self.assertEqual(int(((ids_arr == eot_id) & mo).sum()), 4)
        self.assertEqual(int(((ids_arr == eot_id) & mt).sum()), 0)

        for ctrl in ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>"):
            cid = self.tok.token_to_id(ctrl)
            self.assertFalse(np.any(mo[ids_arr == cid]))

    def test_emoji_at_turn_start_splits_across_multiple_bpe_tokens(self):
        r = {
            "messages": [
                {"role": "user", "content": "Start with emoji"},
                {"role": "assistant", "thinking": "\U0001f914", "content": "\U0001f389\U0001f680 done"},
                {"role": "assistant", "content": "\U0001f9ea ok"},
            ]
        }
        text = render(r)
        _, _, offsets = encode_with_offsets(self.tok, text)
        spans = assistant_spans(text)
        mo = model_output_mask(text, offsets, spans)

        think_pos = text.index("\U0001f914")
        party_pos = text.index("\U0001f389")
        tube_pos = text.index("\U0001f9ea")

        think_toks = [i for i, (a, b) in enumerate(offsets) if a <= think_pos < b]
        party_toks = [i for i, (a, b) in enumerate(offsets) if a <= party_pos < b]
        tube_toks = [i for i, (a, b) in enumerate(offsets) if a <= tube_pos < b]

        self.assertTrue(len(think_toks) >= 2 and not any(mo[i] for i in think_toks))
        self.assertTrue(len(party_toks) >= 2 and all(mo[i] for i in party_toks))
        self.assertTrue(len(tube_toks) >= 2 and all(mo[i] for i in tube_toks))

    def test_empty_and_zero_length_offset_edge_cases(self):
        self.assertEqual(len(model_output_mask("", None, [(0, 5)])), 0)
        self.assertEqual(len(model_output_mask("abc", np.zeros((0, 2), dtype=np.int64), [(0, 3)])), 0)
        off = np.array([[0, 0], [0, 2], [2, 2], [2, 5]], dtype=np.int64)
        mask = model_output_mask("hello", off, [(1, 3)])
        self.assertEqual(mask.tolist(), [False, True, False, False])


class TestAggregateAndWorker(unittest.TestCase):
    def test_aggregate_bpb_reply_tool_call_and_tool_args(self):
        parts = [
            {
                "rank": 0,
                "sessions": 3,
                "bits": 300.0,
                "bytes": 100,
                "bits_tool": 120.0,
                "bytes_tool": 30,
                "bits_args": 60.0,
                "bytes_args": 20,
                "bits_all": 900.0,
                "bytes_all": 400,
                "tokens": 250,
                "scored_tokens": 247,
                "model_tokens": 60,
                "roundtrip_failures": [],
                "offset_failures": [],
                "causal": {"ok": True, "max_diff": 1e-6},
                "seconds": 1.24,
            },
            {
                "rank": 1,
                "sessions": 2,
                "bits": 200.0,
                "bytes": 150,
                "bits_tool": 80.0,
                "bytes_tool": 50,
                "bits_args": 40.0,
                "bytes_args": 30,
                "bits_all": 600.0,
                "bytes_all": 350,
                "tokens": 180,
                "scored_tokens": 178,
                "model_tokens": 55,
                "roundtrip_failures": [],
                "offset_failures": [],
                "seconds": 1.86,
            },
        ]
        res = aggregate(parts, gpus=2, seconds=2.0)
        self.assertAlmostEqual(res["bpb"], 500.0 / 250.0)
        self.assertAlmostEqual(res["bpb_tool_call"], 200.0 / 80.0)
        self.assertAlmostEqual(res["bpb_tool_args"], 100.0 / 50.0)
        self.assertAlmostEqual(res["bpb_reply"], 300.0 / 170.0)
        self.assertAlmostEqual(res["bpb_all"], 1500.0 / 750.0)
        self.assertTrue(res["offsets_check"] and res["roundtrip_check"] and res["causal_check"])

    def _write_submission(self, d, tok_path, with_token_offsets=True, prompt_bias=0.0):
        code = f"""
import torch
from tokenizers import Tokenizer

class SynthCausalModel:
    context = 512
    bos_id = None

    def __init__(self):
        self.tok = Tokenizer.from_file({tok_path!r})
        self.vocab = self.tok.get_vocab_size()
        self.eot_id = self.tok.token_to_id("<|eot_id|>")
        self.end_hdr = self.tok.token_to_id("<|end_header_id|>")

    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)
"""
        if with_token_offsets:
            code += """
    def token_offsets(self, text):
        return self.tok.encode(text, add_special_tokens=False).offsets
"""
        code += f"""
    def logits(self, input_ids):
        B, T = input_ids.shape
        out = torch.zeros((B, T, self.vocab), dtype=torch.float32, device=input_ids.device)
        nxt = (input_ids + 7) % self.vocab
        out.scatter_(2, nxt.unsqueeze(-1), 2.5)
        out[:, :, self.eot_id] += 3.0
        if {prompt_bias!r} != 0.0:
            is_hdr = (input_ids == self.end_hdr).unsqueeze(-1).float()
            out[:, :, 0:1] += is_hdr * {prompt_bias!r}
        return out

def load(ckpt, device):
    return SynthCausalModel()
"""
        sub_dir = os.path.join(d, f"sub_{int(with_token_offsets)}_{prompt_bias}")
        os.makedirs(sub_dir, exist_ok=True)
        with open(os.path.join(sub_dir, "model.py"), "w", encoding="utf-8") as f:
            f.write(code)
        return sub_dir

    def test_worker_bits_decode_offsets_and_multiworker_split(self):
        tok = build_test_bpe_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tok.json")
            tok.save(tok_path)
            sessions = [
                {"id": "s_multi", "text": render(make_multi_turn_record())},
                {
                    "id": "s_no_tools",
                    "text": render({
                        "system": "Brief assistant.",
                        "messages": [
                            {"role": "user", "content": "Say bonjour \U0001f30d"},
                            {"role": "assistant", "thinking": "French greeting", "content": "Bonjour \U0001f30d!"},
                        ],
                    }),
                },
                {
                    "id": "s_three_tools",
                    "text": render({
                        "messages": [
                            {"role": "user", "content": "Run 3 tools"},
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {"name": "a", "arguments": '{"k": 1}'},
                                    {"name": "b", "arguments": '{"k": "\u4e8c"}'},
                                    {"name": "c", "arguments": '{"k": [3]}'},
                                ],
                            },
                            {"role": "tool", "content": "ok1"},
                            {"role": "assistant", "thinking": "Wrap up", "content": "All 3 finished."},
                        ]
                    }),
                },
            ]
            sess_path = os.path.join(tmp, "sessions.jsonl.gz")
            with gzip.open(sess_path, "wt", encoding="utf-8") as f:
                for s in sessions:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")

            sub_off = self._write_submission(tmp, tok_path, with_token_offsets=True)
            sub_dec = self._write_submission(tmp, tok_path, with_token_offsets=False)

            part_off = worker(sub_off, sub_off, sess_path, 0, 1, None, device=torch.device("cpu"), causal=True)
            part_dec = worker(sub_dec, sub_dec, sess_path, 0, 1, None, device=torch.device("cpu"), causal=False)
            agg_1 = aggregate([part_off], gpus=0, seconds=0.1)

            self.assertTrue(agg_1["roundtrip_check"] and agg_1["offsets_check"] and agg_1["causal_check"])
            self.assertEqual(part_dec["offset_failures"], [])
            self.assertAlmostEqual(part_dec["bits_args"], part_off["bits_args"], places=5)
            self.assertEqual(part_dec["bytes_args"], part_off["bytes_args"])

            p0 = worker(sub_off, sub_off, sess_path, 0, 2, os.path.join(tmp, "p0.json"), device=torch.device("cpu"), causal=False)
            p1 = worker(sub_off, sub_off, sess_path, 1, 2, os.path.join(tmp, "p1.json"), device=torch.device("cpu"), causal=False)
            agg_2 = aggregate([p0, p1], gpus=2, seconds=0.1)
            for key in ("bpb", "bpb_tool_args", "bpb_tool_call", "bpb_reply", "bpb_all", "tokens", "sessions"):
                self.assertAlmostEqual(agg_2[key], agg_1[key], places=6)

            # Perturbing logits on the newline right after <|end_header_id|> changes bpb_all but leaves AgenticBPB invariant
            sub_pert = self._write_submission(tmp, tok_path, with_token_offsets=True, prompt_bias=6.0)
            part_pert = worker(sub_pert, sub_pert, sess_path, 0, 1, None, device=torch.device("cpu"), causal=False)
            agg_pert = aggregate([part_pert], gpus=0, seconds=0.1)
            self.assertNotAlmostEqual(agg_pert["bpb_all"], agg_1["bpb_all"], places=4)
            self.assertAlmostEqual(agg_pert["bpb_tool_args"], agg_1["bpb_tool_args"], places=6)

    def test_worker_offset_failure_does_not_add_unscored_bytes_to_denominator(self):
        tok = build_test_bpe_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tok.json")
            tok.save(tok_path)
            code = f"""
import torch
from tokenizers import Tokenizer

class BadOffsetsModel:
    context = 128
    bos_id = None
    def __init__(self):
        self.tok = Tokenizer.from_file({tok_path!r})
        self.vocab = self.tok.get_vocab_size()
    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids
    def detokenize(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)
    def token_offsets(self, text):
        return [(0, 1)]
    def logits(self, input_ids):
        B, T = input_ids.shape
        return torch.zeros((B, T, self.vocab), dtype=torch.float32, device=input_ids.device)

def load(ckpt, device):
    return BadOffsetsModel()
"""
            sub_dir = os.path.join(tmp, "bad_sub")
            os.makedirs(sub_dir, exist_ok=True)
            with open(os.path.join(sub_dir, "model.py"), "w", encoding="utf-8") as f:
                f.write(code)
            sess_path = os.path.join(tmp, "sess.jsonl")
            r = {"messages": [{"role": "user", "content": "hi"},
                              {"role": "assistant", "content": "hello", "tool_calls": [{"name": "sh", "arguments": "{}"}]}]}
            with open(sess_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "s_bad", "text": render(r)}) + "\n")
            part = worker(sub_dir, sub_dir, sess_path, 0, 1, None, device=torch.device("cpu"), causal=False)
            agg = aggregate([part], gpus=0, seconds=0.1)
            self.assertFalse(agg["offsets_check"])
            self.assertTrue(math.isnan(agg["bpb_tool_args"]) and agg["bytes_tool_args"] == 0)


if __name__ == "__main__":
    unittest.main()
