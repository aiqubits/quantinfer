"""The Rust test runs in the package directory, the verifier in the workspace."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from paired_quality import compare, host_has_vnni, host_supports_pair, main, qualified_integer_formats


class QualityPair(unittest.TestCase):
    def setUp(self):
        self.control = dict(variant='q4_ggml', status='passed', quality_status='passed',
                            artifact_verification_complete=True, failures=[], source_commit='ref',
                            artifact_sha256='a', reference_sha256='b', test_executable_sha256='c',
                            effective_isa='Avx512', effective_threads=1, inventory={'w': 'q4'},
                            baseline={'correct': 22}, protocol={'version': 1}, perplexity_ratio=1.12,
                            actual={'correct': 22, 'token_normalized_correct': 23})
        self.test = dict(self.control, variant='q4_vnni')

    def test_integer_matrix_qualifies_each_completed_pair_independently(self):
        def job(name, result='success'):
            return dict(name=name, head_sha='abc', status='completed', conclusion=result)

        def eligible(rows):
            return qualified_integer_formats(dict(total_count=len(rows), jobs=rows), 'abc')

        jobs = [job('reference'), job('quality (q8_0_integer)'), job('quality (q6_k_integer)'),
                job('quality (q4_k_integer)', 'failure'), job('quality (q5_k_integer)', 'failure')]
        self.assertEqual(eligible([*jobs, job('integer-formats', None)]), ['q6_k', 'q8_0'])
        self.assertEqual(eligible([jobs[0], *[dict(row, conclusion='skipped') for row in jobs[1:]]]), [])
        self.assertEqual(eligible([dict(row, conclusion='success') for row in jobs]),
                         ['q4_k', 'q5_k', 'q6_k', 'q8_0'])
        for rows in [jobs[1:], jobs[:-1], jobs + [jobs[1]], [job('reference', 'failure'), *jobs[1:]],
                     [*jobs[:-1], dict(jobs[-1], head_sha='old')],
                     [*jobs[:-1], dict(jobs[-1], status='in_progress')]]:
            with self.assertRaises(ValueError):
                eligible(rows)
        with self.assertRaises(ValueError):
            qualified_integer_formats(dict(total_count=10, jobs=jobs), 'abc')

    def test_absolute_paths_cross_working_directories(self):
        root = Path(__file__).resolve().parents[1]
        workflow = (root / '.github/workflows/qwen3-task-quality.yml').read_text()
        self.assertIn('CONTROL_REPORT: ${{ github.workspace }}/control.json', workflow)
        self.assertIn('QUANTINFER_QWEN3_TASK_REPORT="$CONTROL_REPORT"', workflow)
        with tempfile.TemporaryDirectory() as work:
            paths = [Path(work) / name for name in ('control.json', 'task-quality.json')]
            for path, row in zip(paths, (self.control, self.test)):
                path.write_text(json.dumps(row))
            subprocess.run([sys.executable, root / 'benches/paired_quality.py', *paths],
                           cwd=root / 'crates/quantinfer', check=True, capture_output=True)

    def test_online_pair_checks_each_cpu_and_never_substitutes_the_kv_candidate(self):
        self.assertTrue(host_has_vnni('flags : avx2 fma avx_vnni', online=True))
        self.assertFalse(host_has_vnni('flags : avx2 fma', online=True))
        self.assertTrue(host_supports_pair('flags : avx2 fma', online=True, vnni=False))
        self.assertFalse(host_supports_pair('flags : avx2 fma\nflags : avx2', online=True, vnni=False))
        self.assertTrue(host_supports_pair('flags : avx2', online=False, vnni=False))
        for isa in ['Avx2', 'Avx512', 'Scalar']:
            control = dict(self.control, effective_isa=isa, variant='q6_k_ggml')
            online = dict(control, variant='q6_k_integer', online_attention=True,
                          online_query_rows=1024*28, actual=dict(control['actual'], predicted_perplexity_tokens=1024))
            if isa == 'Scalar':
                with self.assertRaises(ValueError):
                    compare(control, online)
            else:
                compare(control, online)
            with self.assertRaises(ValueError):
                compare(dict(control, variant='q4_ggml', kv_storage='f32'),
                        dict(online, variant='q4_q8_kv', kv_storage='q8_0'), kv_q8=True)

    def test_online_attention_requires_real_candidate_dispatch(self):
        self.assertFalse(host_has_vnni('flags : avx2 avx_vnni', online=True))
        self.assertTrue(host_has_vnni('flags : avx2 avx512f avx512vl avx512_vnni', online=True))
        actual = dict(self.test['actual'], predicted_perplexity_tokens=1024)
        candidate = dict(self.test, online_attention=True, online_query_rows=1024*28, actual=actual)
        compare(self.control, candidate)
        for changes in [dict(online_attention=False), dict(online_attention='true'),
                        dict(online_query_rows=True), dict(online_query_rows=1024*28+1),
                        dict(online_query_rows=1016*28)]:
            with self.assertRaises(ValueError):
                compare(self.control, dict(candidate, **changes))
        with self.assertRaises(ValueError):
            compare(dict(candidate, variant='q4_ggml'), candidate)

    def test_incomplete_or_changed_pair_fails(self):
        for change in (dict(artifact_sha256='other'), dict(effective_threads=2),
                       dict(status='failed'), dict(quality_status='failed'),
                       dict(failures=['correct']), dict(artifact_verification_complete=False)):
            with self.assertRaises(ValueError):
                compare(self.control, dict(self.test, **change))

    def test_runner_capabilities_and_missing_report(self):
        wide = 'flags : avx2 avx512f avx512vl avx512_vnni'
        narrow = 'flags : avx2 avx_vnni'
        self.assertTrue(host_has_vnni(wide + '\n' + narrow))
        for host in ('', 'flags : avx2', 'flags : avx512_vnni avx2', wide + '\nflags : avx2'):
            self.assertFalse(host_has_vnni(host))
        with tempfile.TemporaryDirectory() as work:
            first = Path(work) / 'control.json'
            first.write_text(json.dumps(self.control))
            with self.assertRaisesRegex(SystemExit, 'VNNI candidate report is missing'):
                main([first, Path(work) / 'missing.json'])
            first.write_text(json.dumps(dict(self.control, variant='q6_k_ggml')))
            with self.assertRaisesRegex(SystemExit, 'activation candidate report is missing'):
                main([first, Path(work) / 'missing.json'])

    def test_q8_kv_is_separate_from_activation_quality(self):
        control = dict(self.control, kv_storage='f32', actual=dict(self.control['actual'], perplexity=50),
                       protocol={'gates': {'maximum_raw_accuracy_lost_questions': 2,
                                           'maximum_token_normalized_accuracy_lost_questions': 2}})
        candidate = dict(control, variant='q4_q8_kv', kv_storage='q8_0',
                         actual=dict(control['actual'], perplexity=51))
        compare(control, candidate, kv_q8=True)
        with self.assertRaises(ValueError):
            compare(control, candidate)
        with self.assertRaises(ValueError):
            compare(control, dict(candidate, variant='q4_vnni'))
        for changes in [dict(kv_storage='f32'), dict(variant='q4_vnni'), dict(artifact_sha256='other')]:
            with self.assertRaises(ValueError):
                compare(control, dict(candidate, **changes), kv_q8=True)
        for change in [dict(correct=19), dict(token_normalized_correct=20),
                       dict(perplexity=51.001), dict(perplexity=float('nan'))]:
            with self.assertRaises(ValueError):
                compare(control, dict(candidate, actual=dict(candidate['actual'], **change)), kv_q8=True)

    def test_no_cross_format_integer_evidence(self):
        for name in ('q4_k', 'q5_k', 'q6_k', 'q8_0'):
            control = dict(self.control, variant=name + '_ggml')
            candidate = dict(self.test, variant=name + '_integer')
            compare(control, candidate)
            with self.assertRaises(ValueError):
                compare(control, self.test)
            with self.assertRaises(ValueError):
                compare(self.control, candidate)
