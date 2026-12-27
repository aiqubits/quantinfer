"""Offline invariants for pinned standard and extended public cohorts."""
import json
import unittest

from qwen3_task_reference import PROTOCOL, split_perplexity


class PerplexitySelectionTests(unittest.TestCase):
    def test_every_target_is_scored_once_without_split_leakage(self):
        standard = json.loads(PROTOCOL.read_text())
        extended = json.loads(PROTOCOL.with_name("protocol-extended.json").read_text())
        for p, n in [(standard, 1024), (extended, 8192)]:
            selection = p["selection"]
            tokens = list(range(n + 1))
            windows = split_perplexity(tokens, selection)
            self.assertEqual([t for window in windows for t in window[1:]], tokens[1:])
            self.assertEqual([w[0] for w in windows], list(range(0, n, 128)))
            for invalid in (tokens[:-1], tokens + [0]):
                with self.assertRaises(ValueError):
                    split_perplexity(invalid, selection)
        for key in ("gates", "datasets", "mixed_precision", "model_manifest"):
            self.assertEqual(standard[key], extended[key])
        for key in ("calibration_validation_first_tokens", "calibration_window_tokens",
                    "piqa_continuation", "piqa_prompt", "maximum_context"):
            self.assertEqual(standard["selection"][key], extended["selection"][key])


if __name__ == "__main__":
    unittest.main()
