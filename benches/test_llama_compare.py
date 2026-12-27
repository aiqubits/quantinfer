"""Cross-runtime speed observations are separate from bit-exact native gates."""
import copy
from pathlib import Path
import unittest

from llama_compare import LLAMA, METRICS, summarize


class ComparisonTests(unittest.TestCase):
    def test_long_context_extends_all_existing_gates(self):
        from llama_compare import FIXTURE, workloads
        base = workloads(2048)
        self.assertEqual(len(base), 6)
        self.assertEqual(workloads(4096), base + [(4096, 2, 8)])
        self.assertEqual(workloads(8192), base + [(4096, 2, 8), (8192, 2, 8)])
        with self.assertRaises(ValueError):
            workloads(3072)
        self.assertEqual(len(FIXTURE['LONG_PATTERN']), 8)
        # One argument on Linux may occupy at most 32 pages, including NUL.
        self.assertLess(len(','.join(map(str, FIXTURE['LONG_PATTERN'] * 1024))), 131072)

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


class VnniEvidenceTests(unittest.TestCase):
    def test_requires_both_phases(self):
        from llama_compare import verify_dispatch
        cpu = {f'ggml_q4_{phase}': dict(vnni_calls=196, strict_calls=0)
               for phase in ('prefill', 'decode')}
        verify_dispatch(cpu, True)
        verify_dispatch({}, False)
        with self.assertRaises(ValueError):
            verify_dispatch(cpu, False)
        for phase in ('prefill', 'decode'):
            missing = cpu.copy()
            del missing[f'ggml_q4_{phase}']
            with self.assertRaises(ValueError):
                verify_dispatch(missing, True)

    def test_online_must_match_completed_tiles_and_quality_mode(self):
        from llama_compare import verify_dispatch
        cpu = {f'ggml_q4_{phase}': dict(vnni_calls=196, strict_calls=0)
               for phase in ('prefill', 'decode')}
        rows = 24 * 28
        hit = dict(kernel='gqa_online_8x2', isa='Avx512', query_rows=rows)
        verify_dispatch(dict(cpu, gqa_online=hit), True, online_rows=rows)
        for counters in [{}, dict(gqa_online=dict(hit, query_rows=rows-8)),
                         dict(gqa_online=dict(hit, isa='Avx2')),
                         dict(gqa_online=hit, gqa_prefill={'query_rows': 4})]:
            with self.assertRaises(ValueError):
                verify_dispatch({**cpu, **counters}, True, online_rows=rows)
        with self.assertRaises(ValueError):
            verify_dispatch(dict(cpu, gqa_online=hit), True)

    def test_requires_same_revision_model_and_calibration(self):
        import json
        import tempfile
        from llama_compare import verified_vnni
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for variant, name in [('q4_ggml', 'control.json'), ('q4_vnni', 'task-quality.json')]:
                (root / name).write_text(json.dumps(dict(
                    variant=variant, status='passed', quality_status='passed', failures=[],
                    source_commit='abc', artifact_sha256='sha', artifact_verification_complete=True,
                    reference_sha256='ref', test_executable_sha256='exe', inventory={'w': 'q4'},
                    baseline={'correct': 22}, protocol={'version': 1}, effective_isa='Avx512',
                    effective_threads=1, perplexity_ratio=1.14,
                    actual={'correct': 23, 'token_normalized_correct': 22})))
            with self.assertRaises(ValueError):
                verified_vnni(root, 'abc', 'sha', 'q4_0')
            (root / 'imatrix.sha256').write_text('d' * 64 + '  imatrix.json\n')
            self.assertEqual(verified_vnni(root, 'abc', 'sha', 'q4_0')['mode'], 'q8_vnni')
            for args in [('xyz', 'sha', 'q4_0'), ('abc', 'wrong', 'q4_0'), ('abc', 'sha', 'q4_k')]:
                with self.assertRaises(ValueError):
                    verified_vnni(root, *args)


class IntegerEvidenceTests(unittest.TestCase):
    def test_integer_counts_are_per_phase_and_per_format(self):
        from llama_compare import INTEGER_DTYPES, verify_dispatch

        for dtype in INTEGER_DTYPES:
            cpu = {f'integer_{phase}': {dtype: 196} for phase in ('prefill', 'decode')}
            verify_dispatch(cpu, False, dtype)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, False)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, True, dtype)
            for phase in ('prefill', 'decode'):
                for counts in ({}, {dtype: 0}, {'q8_0' if dtype != 'q8_0' else 'q6_k': 1}):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, f'integer_{phase}': counts}, False, dtype)

    def test_w8_panel_counts_cover_both_phases_or_use_row_fallback(self):
        from llama_compare import verify_dispatch

        cpu = dict(effective_isa='Avx2', integer_prefill={'q8_0': 196}, integer_decode={'q8_0': 1568})
        verify_dispatch(cpu, False, 'q8_0')
        panel = dict(isa='Avx512', output_channels=16)
        cpu.update(ggml_q8_prefill=dict(panel, vnni_calls=196), ggml_q8_decode=dict(panel, vnni_calls=1568))
        with self.assertRaises(ValueError):
            verify_dispatch(cpu, False, 'q8_0')
        cpu['effective_isa'] = 'Avx512'
        verify_dispatch(cpu, False, 'q8_0')
        for phase in ('prefill', 'decode'):
            key = f'ggml_q8_{phase}'
            missing = cpu.copy()
            del missing[key]
            with self.assertRaises(ValueError):
                verify_dispatch(missing, False, 'q8_0')
            with self.assertRaises(ValueError):
                verify_dispatch({**cpu, key: dict(panel, vnni_calls=1)}, False, 'q8_0')

    def test_no_reuse_across_files_commits_or_formats(self):
        import json
        import tempfile
        from llama_compare import INTEGER_DTYPES, verified_integer

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            common = dict(status='passed', quality_status='passed', failures=[],
                          source_commit='abc', artifact_sha256='sha', artifact_verification_complete=True,
                          reference_sha256='ref', test_executable_sha256='exe', inventory={'w': 196},
                          baseline={'correct': 22}, protocol={'version': 1}, effective_isa='Avx2',
                          effective_threads=1, perplexity_ratio=1.14,
                          actual={'correct': 23, 'token_normalized_correct': 22})
            for dtype in INTEGER_DTYPES:
                for mode, name in [('ggml', 'control.json'), ('integer', 'task-quality.json')]:
                    (root / name).write_text(json.dumps(dict(common, variant=f'{dtype}_{mode}')))
                self.assertEqual(verified_integer(root, 'abc', 'sha', dtype)['mode'], 'integer')
                imatrix = root / 'imatrix.sha256'
                imatrix.write_text('a' * 64 + '  imatrix.json\n')
                if dtype in ('q4_k', 'q5_k'):
                    self.assertEqual(verified_integer(root, 'abc', 'sha', dtype)['imatrix_sha256'], 'a'*64)
                    imatrix.write_text('malformed')
                with self.assertRaises(ValueError):
                    verified_integer(root, 'abc', 'sha', dtype)
                imatrix.unlink()
                wrong = 'q5_k' if dtype != 'q5_k' else 'q8_0'
                for args in [('xyz', 'sha', dtype), ('abc', 'other', dtype), ('abc', 'sha', wrong),
                             ('abc', 'sha', 'q4_0'), ('abc', 'sha', 'f32')]:
                    with self.assertRaises(ValueError):
                        verified_integer(root, *args)
                (root / 'control.json').write_text(json.dumps(dict(common, variant=f'{dtype}_ggml',
                                                                    status='failed')))
                with self.assertRaises(ValueError):
                    verified_integer(root, 'abc', 'sha', dtype)
