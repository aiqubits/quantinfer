"""Reject incomplete shards and recompute gates from every process report."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from workload import MEMORY, TIMINGS, digest
from workload_matrix import (FIXTURE, LIMITS, ROOT, SHARDS, MatrixFailure, aggregate, check_summary)

CURRENT, REFERENCE = 'a' * 40, 'b' * 40


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(directory):
    manifest = json.loads((ROOT / 'model-zoo/manifests/qwen3-0.6b.json').read_text())
    configurations = {'-'.join(c[k] for k in ('dtype', 'profile', 'codec')): c
                      for c in FIXTURE['configurations'](2, True)}
    paths = {}
    for shard, labels in SHARDS.items():
        base = directory / shard / 'workload-results'
        entries = []
        for label in labels:
            config = configurations[label]
            entry = {'label': label, 'configuration': config,
                     'files': [{'path': 'qif.json' if config['profile'] == 'package' else 'temporary-model',
                                'sha256': 'c' * 64, 'bytes': 4096}], 'cases': []}
            entries.append(entry)
            for length, threads in config['workloads']:
                tokens = FIXTURE['SHORT'] if length == 26 else FIXTURE['LONG_PATTERN'] * (length // 8)
                case = {'name': f'{label}-{length}-t{threads}', 'tokens': tokens, 'threads': threads}
                result = {'case': case, 'raw': [], 'status': 'passed', 'failures': [],
                          'steal_fraction': 0, 'tokens': list(range(8)),
                          'cpu_before': {cpu: [0] * 8 for cpu in ('cpu0', 'cpu2')},
                          'cpu_after': {cpu: [100] + [0] * 7 for cpu in ('cpu0', 'cpu2')},
                          'cli_sha256': {'reference': 'd' * 64, 'current': 'e' * 64}}
                entry['cases'].append(result)
                for kind in ('reference', 'current'):
                    for suffix in ('warmup', '1', '2', '3'):
                        name = f'{kind}-{suffix}'
                        path = base / case['name'] / f'{name}.json'
                        metrics = {k: 100 for k in (*TIMINGS, *MEMORY, 'kv_cache_bytes', 'kv_cache_capacity_bytes')}
                        metrics.update(decode_tokens=8, max_sequence_length=length + 16,
                                       prefill_chunk_size=min(128, length),
                                       cpu_execution={'requested_isa': 'Avx2', 'effective_isa': 'Avx2',
                                                      'effective_threads': threads, 'requested_threads': threads,
                                                      'matmul_dispatch': [{'isa': 'Avx2'}]})
                        write(path, {'metrics': metrics, 'artifact_sha256': 'c' * 64,
                                     'artifact_digest_scope': 'manifest' if config['profile'] == 'package' else 'whole_file',
                                     'cli_sha256': result['cli_sha256'][kind]})
                        path.with_suffix('.log').write_text('generated_tokens=[0, 1, 2, 3, 4, 5, 6, 7]\n')
                        process = path.with_suffix('.process.json')
                        write(process, {'schema_version': 1, 'outcome': 'success', 'returncode': 0,
                                        'binding': {'label': name, 'cli_sha256': result['cli_sha256'][kind],
                                                    'artifact_sha256': 'c' * 64,
                                                    'artifact_digest_scope': 'manifest' if config['profile'] == 'package' else 'whole_file'}})
                        result['raw'].append({'label': name, 'report': path.name, 'sha256': digest(path),
                                              'stdout_sha256': digest(path.with_suffix('.log')),
                                              'process_report': process.name, 'process_sha256': digest(process),
                                              'cpu_execution': metrics['cpu_execution']})
        summary = base / 'summary.json'
        write(summary, {'status': 'passed', 'long_context': True, 'partial_labels': ','.join(labels),
                        'code_commits': {'current': CURRENT, 'reference': REFERENCE}, 'limits': LIMITS,
                        'model_id': manifest['model_id'], 'source_revision': manifest['source_revision'],
                        'source_files': [*manifest['artifacts'], manifest['weights']],
                        'source_manifest_sha256': digest(ROOT / 'model-zoo/manifests/qwen3-0.6b.json'),
                        'driver_sha256': digest(ROOT / 'benches/qwen3-workload.py'),
                        'sampler_sha256': digest(ROOT / 'benches/workload.py'),
                        'process_telemetry_sha256': digest(ROOT / 'benches/process_telemetry.py'),
                        'host_before': {'architecture': 'x86_64', 'affinity': [0, 2]}, 'artifacts': entries})
        paths[shard] = summary
    for dtype in ('q4_k', 'q5_k', 'q6_k'):
        rows = [{'isa': isa, 'requested_threads': t, 'effective_threads': t, 'case': name,
                 'prompt_tokens': n, 'decode_steps': 4, 'prefill_chunk_size': 32,
                 'kernels': ['fixture'], 'max_logit_error': 0, 'max_kv_error': 0}
                for isa in ('Scalar', 'Avx2') for t in (1, 4)
                for name, n in (('english', 26), ('long_prefill', 256))]
        write(directory / 'native-k/k-simd' / f'{dtype}-quality.json',
              {'source_commit': CURRENT, 'passed': True, 'source_revision': manifest['source_revision'],
               'output_rows': True, 'workloads': rows})
    return paths


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = fixture(self.root)

    def test_complete_matrix_has_fifteen_artifacts_nineteen_cases(self):
        result = aggregate(self.root, CURRENT, REFERENCE)
        self.assertTrue(result['passed'])
        self.assertEqual((result['artifacts'], result['workloads']), (15, 19))

    def test_failed_upstream_status_cannot_be_overridden_by_green_processes(self):
        path = self.paths['baseline']
        summary = json.loads(path.read_text())
        summary['status'] = 'failed'
        write(path, summary)
        with self.assertRaisesRegex(MatrixFailure, 'baseline: incomplete/failed'):
            check_summary(path, 'baseline', CURRENT, REFERENCE)
        with self.assertRaises(MatrixFailure) as rejected:
            aggregate(self.root, CURRENT, REFERENCE)
        shards = {s['shard']: s for s in rejected.exception.shards}
        self.assertFalse(shards['baseline']['passed'])
        self.assertTrue(all('ratios' in c for c in shards['baseline']['cases']))

    def test_replay_binds_steal_to_both_selected_cores_and_the_original_limit(self):
        path = self.paths['baseline']
        original = json.loads(path.read_text())
        for change in ('missing', 'wrong_core', 'rollback', 'forged', 'excess', 'exact'):
            with self.subTest(change=change):
                summary = copy.deepcopy(original)
                case = summary['artifacts'][0]['cases'][0]
                if change == 'missing':
                    del case['cpu_before']
                elif change == 'wrong_core':
                    summary['host_before']['affinity'] = [0, 1]
                elif change == 'rollback':
                    case['cpu_before']['cpu0'][3] = 1
                else:
                    ticks = 3 if change == 'excess' else 2
                    case['cpu_after']['cpu2'] = [100 - ticks] + [0] * 6 + [ticks]
                    case['steal_fraction'] = 0 if change == 'forged' else ticks / 200
                write(path, summary)
                if change == 'exact':
                    self.assertTrue(check_summary(path, 'baseline', CURRENT, REFERENCE)['passed'])
                else:
                    with self.assertRaisesRegex(MatrixFailure, 'CPU (counters|steal)'):
                        check_summary(path, 'baseline', CURRENT, REFERENCE)

    def test_boolean_steal_and_vetoed_case_cannot_pass_with_valid_processes(self):
        path = self.paths['gguf']
        original = json.loads(path.read_text())
        for changes, error in [({'steal_fraction': False}, 'CPU steal gate failed'),
                               ({'failures': None}, 'upstream case rejected'),
                               ({'status': 'failed'}, 'upstream case rejected')]:
            summary = copy.deepcopy(original)
            summary['artifacts'][0]['cases'][0].update(changes)
            write(path, summary)
            with self.assertRaisesRegex(MatrixFailure, error):
                check_summary(path, 'gguf', CURRENT, REFERENCE)

    def test_failed_matrix_replays_every_case_and_identifies_independent_failures(self):
        import subprocess
        import sys
        names = []
        for shard, label in [('containers', 'reference-2'), ('gguf', 'current-1')]:
            path = self.paths[shard]
            summary = json.loads(path.read_text())
            case = summary['artifacts'][1]['cases'][0]
            name = case['case']['name']
            names.append(name)
            raw = next(r for r in case['raw'] if r['label'] == label)
            report_path = path.parent / name / raw['report']
            report = json.loads(report_path.read_text())
            report['metrics']['prefill_ms'] = 130
            write(report_path, report)
            raw['sha256'] = digest(report_path)
            if shard == 'containers':
                summary['status'] = case['status'] = 'failed'
                case['failures'] = ['unverified reason']
            write(path, summary)
        output = self.root / 'result.json'
        process = subprocess.run([sys.executable, str(ROOT / 'benches/workload_matrix.py'),
                                  '--directory', str(self.root), '--current-commit', CURRENT,
                                  '--reference-commit', REFERENCE, '--output', str(output)],
                                 capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        result = json.loads(output.read_text())
        self.assertFalse(result['passed'])
        self.assertCountEqual(result['failed_cases'], names)
        cases = {case['name']: case for s in result['shards'] for case in s['cases']}
        self.assertEqual(len(cases), 19)
        self.assertEqual(sum('ratios' in c for c in cases.values()), 17)
        self.assertIn('reference: unstable prefill_ms', cases[names[0]]['error'])
        self.assertIn('current: unstable prefill_ms', cases[names[1]]['error'])
        self.assertNotIn('unverified reason', result['error'])

    def test_separate_numerical_artifacts_still_require_each_format_once(self):
        distributed = []
        for dtype in ('q4_k', 'q5_k', 'q6_k'):
            source = self.root / 'native-k/k-simd' / f'{dtype}-quality.json'
            target = self.root / f'qwen3-k-numerics-{dtype}/k-simd' / source.name
            target.parent.mkdir(parents=True)
            source.rename(target)
            distributed.append(target)
        result = aggregate(self.root, CURRENT, REFERENCE)
        self.assertTrue(result['passed'])
        self.assertEqual((result['artifacts'], result['workloads']), (15, 19))
        duplicate = self.root / 'duplicate/k-simd/q4_k-quality.json'
        duplicate.parent.mkdir(parents=True)
        duplicate.write_bytes(distributed[0].read_bytes())
        with self.assertRaisesRegex(ValueError, 'missing/duplicate K numerical report'):
            aggregate(self.root, CURRENT, REFERENCE)
        duplicate.unlink()
        distributed[-1].unlink()
        with self.assertRaisesRegex(ValueError, 'missing/duplicate K numerical report'):
            aggregate(self.root, CURRENT, REFERENCE)

    def test_missing_or_duplicate_shard_fails(self):
        summary = self.paths['gguf']
        summary.unlink()
        with self.assertRaises(ValueError):
            aggregate(self.root, CURRENT, REFERENCE)
        write(self.root / 'duplicate/summary.json', json.loads(self.paths['baseline'].read_text()))
        with self.assertRaises(ValueError):
            aggregate(self.root, CURRENT, REFERENCE)

    def test_process_report_tampering_and_wrong_binding_are_rejected(self):
        summary = self.paths['containers']
        original = json.loads(summary.read_text())
        case = original['artifacts'][0]['cases'][0]
        raw = case['raw'][0]
        path = summary.parent / case['case']['name'] / raw['process_report']
        good = path.read_bytes()
        changed = json.loads(good)
        changed['binding']['cli_sha256'] = 'f' * 64
        write(path, changed)
        with self.assertRaisesRegex(ValueError, 'process report digest differs'):
            aggregate(self.root, CURRENT, REFERENCE)
        raw['process_sha256'] = digest(path)
        write(summary, original)
        with self.assertRaisesRegex(ValueError, 'process report outcome or identity differs'):
            aggregate(self.root, CURRENT, REFERENCE)
        path.write_bytes(good)

    def test_resource_observations_cannot_exempt_unstable_samples(self):
        summary = self.paths['baseline']
        data = json.loads(summary.read_text())
        case = data['artifacts'][0]['cases'][0]
        raw = case['raw'][1]
        path = summary.parent / case['case']['name'] / raw['report']
        report = json.loads(path.read_text())
        report['metrics']['prefill_ms'] = 126
        write(path, report)
        raw['sha256'] = digest(path)
        telemetry = path.parent / raw['process_report']
        observed = json.loads(telemetry.read_text())
        observed['cgroup_delta'] = {'groups': [{'cpu.stat': {'nr_throttled': 1000}}]}
        write(telemetry, observed)
        raw['process_sha256'] = digest(telemetry)
        write(summary, data)
        with self.assertRaisesRegex(ValueError, 'raw workload gate failed'):
            aggregate(self.root, CURRENT, REFERENCE)

    def test_old_source_changed_thresholds_or_missing_cases_fail(self):
        path = self.paths['baseline']
        original = json.loads(path.read_text())
        for mutation in ('commit', 'limit', 'case', 'long'):
            changed = copy.deepcopy(original)
            if mutation == 'commit': changed['code_commits']['current'] = REFERENCE
            elif mutation == 'limit': changed['limits']['sample_max_min'] = 2
            elif mutation == 'case': changed['artifacts'][-1]['cases'].pop()
            else: changed['long_context'] = False
            write(path, changed)
            with self.assertRaises(ValueError):
                check_summary(path, 'baseline', CURRENT, REFERENCE)

    def test_dropped_raw_sample_or_changed_bytes_fail(self):
        path = self.paths['baseline']
        report = json.loads(path.read_text())
        report['artifacts'][0]['cases'][0]['raw'].pop()
        write(path, report)
        with self.assertRaises(ValueError):
            check_summary(path, 'baseline', CURRENT, REFERENCE)

    def test_green_summary_does_not_hide_noisy_raw_process(self):
        path = self.paths['baseline']
        summary = json.loads(path.read_text())
        case = summary['artifacts'][0]['cases'][0]
        raw = next(r for r in case['raw'] if r['label'] == 'current-1')
        report_path = path.parent / case['case']['name'] / raw['report']
        report = json.loads(report_path.read_text())
        report['metrics']['prefill_ms'] = 126
        write(report_path, report)
        raw['sha256'] = digest(report_path)
        write(path, summary)
        with self.assertRaises(ValueError):
            check_summary(path, 'baseline', CURRENT, REFERENCE)

    def test_digest_and_numerical_completeness_are_required(self):
        path = self.paths['baseline']
        report = json.loads(path.read_text())
        raw = report['artifacts'][0]['cases'][0]['raw'][0]
        (path.parent / report['artifacts'][0]['cases'][0]['case']['name'] / raw['report']).write_text('{}')
        with self.assertRaises(ValueError):
            check_summary(path, 'baseline', CURRENT, REFERENCE)
        # Recreate valid process data, then omit one numerical configuration.
        fixture(self.root)
        path = self.root / 'native-k/k-simd/q6_k-quality.json'
        report = json.loads(path.read_text())
        report['workloads'].pop()
        write(path, report)
        with self.assertRaises(ValueError):
            aggregate(self.root, CURRENT, REFERENCE)


if __name__ == '__main__':
    unittest.main()
