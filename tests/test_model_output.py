"""Model-output-only BPB: assistant spans, token mask, bytes."""
import unittest

import numpy as np

from swe_pretrain.score import assistant_spans, model_output_mask, span_bytes

H = "<|start_header_id|>{}<|end_header_id|>\n"
E = "<|eot_id|>"
TEXT = ("<|begin_of_text|>" + H.format("system") + "S" + E + H.format("user") + "[output]\nlong tool text é" + E +
        H.format("assistant") + "run ls" + E + H.format("user") + "out" + E + H.format("assistant") + "ok ü" + E)


class TestModelOutput(unittest.TestCase):
    def test_spans_cover_only_assistant_content_and_eot(self):
        sp = assistant_spans(TEXT)
        self.assertEqual([TEXT[a:b] for a, b in sp], ["run ls" + E, "ok ü" + E])
        self.assertEqual(span_bytes(TEXT, sp), len(("run ls" + E).encode()) + len(("ok ü" + E).encode()))

    def test_mask_per_character_tokens(self):
        off = np.array([[i, i + 1] for i in range(len(TEXT))])
        m = model_output_mask(TEXT, off, assistant_spans(TEXT))
        got = "".join(c for c, k in zip(TEXT, m) if k)
        self.assertEqual(got, "run ls" + E + "ok ü" + E)

    def test_token_straddling_boundary_goes_by_last_char(self):
        sp = assistant_spans(TEXT)
        a = sp[0][0]
        off = np.array([[a - 3, a + 2], [a + 2, a + 4]])   # first token ends inside the span, second is inside
        self.assertEqual(model_output_mask(TEXT, off, sp).tolist(), [True, True])
        off = np.array([[a - 5, a]])                         # ends right before the span
        self.assertEqual(model_output_mask(TEXT, off, sp).tolist(), [False])


if __name__ == "__main__":
    unittest.main()
