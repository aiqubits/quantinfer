"""Keep per-case diagnostics even if a slow generation fails."""
import io
import json
import unittest
from unittest.mock import patch

from qwen3_heldout import record_cases


class HeldoutTests(unittest.TestCase):
    @patch("qwen3_heldout.time.monotonic", side_effect=[0, 241])
    @patch("qwen3_heldout.evaluate", return_value={"id": "long", "correct": True})
    def test_slow_case_preserves_duration_and_score(self, evaluate, clock):
        output = io.StringIO()
        record_cases("localhost", [{"id": "long"}], {}, output)
        report = json.loads(output.getvalue())
        self.assertTrue(report["complete"])
        self.assertEqual(report["correct"], 1)
        self.assertTrue(report["records"][0]["exceeded_240s"])
        self.assertEqual(report["records"][0]["seconds"], 241)

    @patch("qwen3_heldout.evaluate", side_effect=[{"id": "zh", "correct": True}, TimeoutError("slow")])
    def test_failed_case_keeps_previous_rows_without_total(self, evaluate):
        output = io.StringIO()
        with self.assertRaises(TimeoutError):
            record_cases("localhost", [{"id": "zh"}, {"id": "long"}], {}, output)
        report = json.loads(output.getvalue())
        self.assertFalse(report["complete"])
        self.assertIsNone(report["correct"])
        self.assertEqual(report["records"][0]["id"], "zh")
        self.assertEqual(report["failure"]["id"], "long")
