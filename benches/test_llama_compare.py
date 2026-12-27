"""Cross-runtime speed observations are separate from bit-exact native gates."""
import copy
from pathlib import Path
import unittest

from llama_compare import LLAMA, METRICS, summarize


class ComparisonTests(unittest.TestCase):
    def test_pinned_revision(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('gguf-interop', 'llama-cpu'):
            self.assertIn('ref: ' + LLAMA, (root / f'.github/workflows/{name}.yml').read_text())

    def test_warmup_excluded_divergence_and_noise_visible(self):
        samples = {name: [dict(tokens=[1, token], **dict.fromkeys(METRICS, x))
                          for x in (800, 10, 11, 12)]
                   for name, token in [('llama', 2), ('quantinfer', 3)]}
        result = summarize(samples, .01)
        self.assertTrue(result['stable'])
        self.assertEqual(result['quantinfer']['ttft_ms'], 11)
        self.assertEqual(result['first_different_token'], 1)
        self.assertFalse(summarize(samples, .02)['stable'])
        noisy = copy.deepcopy(samples)
        noisy['llama'][2]['ttft_ms'] = 20
        self.assertFalse(summarize(noisy, 0)['stable'])
        noisy['quantinfer'][1]['tokens'][0] = 42
        with self.assertRaises(ValueError):
            summarize(noisy, 0)

    def test_total_latency_and_per_case_targets(self):
        from llama_compare import assess
        # Times are paired within each observation before taking the median.
        samples = {name: [dict(tokens=[1, 2], prefill_ms=t, ttft_ms=t,
                               profile_decode_tokens_per_sec=rate)
                          for t, rate in [(1, 1), (100, 10), (110, 12), (120, 11)]]
                   for name in ('llama', 'quantinfer')}
        result = summarize(samples, 0)
        self.assertEqual(result['llama']['request_ms'], 200)
        self.assertTrue(assess(result, 256, 'q4_0')['passed'])
        self.assertFalse(assess(result, 2048, 'q4_0')['passed'])
        self.assertTrue(assess(result, 2048, 'q4_k')['passed'])
        self.assertFalse(assess(dict(result, stable=False), 26, 'q4_0')['passed'])
        self.assertFalse(assess(dict(result, first_different_token=0), 26, 'q4_0')['passed'])
        with self.assertRaises(ValueError):
            summarize(samples, 0, pairs=5)
        samples['llama'][1]['ttft_ms'] = float('nan')
        with self.assertRaises(ValueError):
            summarize(samples, 0)
