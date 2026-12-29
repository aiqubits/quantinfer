"""The prefill goal supplements the full matrix without changing its baseline."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from q4_prefill import (DECODE_REFERENCE, EXP_REFERENCE, GGML_LABEL, GGML_REFERENCE, GQA_REFERENCE,
                        LABEL, LONG, ORDERED_REFERENCE, verify)
from test_workload_matrix import CURRENT, REFERENCE, fixture, write
from workload import digest, gqa_dispatch
from workload_matrix import ROOT, read


class PrefillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = fixture(Path(temp.name))['baseline']
        self.root = self.path.parent
        doc = read(self.path)
        entry = next(a for a in doc['artifacts'] if a['label'] == LABEL)
        doc.update(partial_labels=LABEL, artifacts=[entry], converter_sha256='f' * 64)
        probe = 'crates/quantinfer/examples/q4_prefill_state.rs'
        self.inventory = self.root.parent / 'build.sha256'
        self.inventory.write_text(
            f"{digest(ROOT / probe)}  {probe}\n"
            f"{'e'*64}  target/release/quantinfer-cli\n"
            f"{'f'*64}  target/release/quantinfer-convert\n"
            f"{'1'*64}  target/release/examples/q4_prefill_state\n"
            f"{'d'*64}  /runner/tmp/ref/target/release/quantinfer-cli\n"
            f"{'2'*64}  /runner/tmp/ref/target/release/examples/q4_prefill_state\n")
        states = []
        for item in entry['cases']:
            length = len(item['case']['tokens'])
            if item['case']['threads'] == 2:
                states.append({'length': length, 'tokens': item['tokens'],
                               'logits': ['a' * 64] * 9, 'kv': [['b' * 64, 'c' * 64]] * 28})
            for raw in item['raw']:
                if raw['label'].startswith('current-'):
                    cpu = raw['cpu_execution']
                    cpu['packed_q4_prefill'] = {'kernel': 'q4_0_native_packed_4x32', 'rows': 4,
                                                 'columns': 32, 'tiles': (length // 4) * 10752}
                    path = self.root / item['case']['name'] / raw['report']
                    sample = read(path)
                    sample['metrics'].update(cpu_execution=cpu, ttft_ms=85)
                    write(path, sample)
                    raw['sha256'] = digest(path)
        write(self.path, doc)
        for label in ('current', 'reference'):
            write(self.root / f'{label}-state.json', {'isa': 'Avx2', 'threads': 2,
                  'artifact_sha256': 'c' * 64, 'cases': states})

    def test_boundary_and_missed_target_recomputed_from_profiles(self):
        self.assertEqual(verify(self.root, CURRENT, REFERENCE)['ttft_ratio'], 0.85)
        doc = read(self.path)
        case = doc['artifacts'][0]['cases'][-1]
        for raw in case['raw']:
            if raw['label'].startswith('current-'):
                path = self.root / case['case']['name'] / raw['report']
                value = read(path)
                value['metrics']['ttft_ms'] = 85.01
                write(path, value)
                raw['sha256'] = digest(path)
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'TTFT ratio'):
            verify(self.root, CURRENT, REFERENCE)
        cli = subprocess.run([sys.executable, Path(__file__).with_name('q4_prefill.py'), self.root,
                              '--current', CURRENT, '--reference', REFERENCE],
                             text=True, capture_output=True, check=False)
        self.assertNotEqual(cli.returncode, 0)
        self.assertIn('TTFT ratio', cli.stderr)
        failed = json.loads(cli.stdout)
        self.assertFalse(failed['passed'])
        self.assertAlmostEqual(failed['ttft_ratio'], 0.8501)
        self.assertEqual(len(failed['cases']), 5)

    def test_failed_short_timing_preserves_other_shapes_and_requires_exact_replay(self):
        doc = read(self.path)
        short = doc['artifacts'][0]['cases'][1]
        path = self.root / short['case']['name']
        raw = next(r for r in short['raw'] if r['label'] == 'reference-2')
        sample = read(path / raw['report'])
        sample['metrics']['ttft_ms'] *= 2
        write(path / raw['report'], sample)
        raw['sha256'] = digest(path / raw['report'])
        doc['status'] = short['status'] = 'failed'
        write(self.path, doc)
        cli = subprocess.run([sys.executable, Path(__file__).with_name('q4_prefill.py'), self.root,
                              '--current', CURRENT, '--reference', REFERENCE],
                             text=True, capture_output=True, check=False)
        self.assertNotEqual(cli.returncode, 0)
        result = json.loads(cli.stdout)
        self.assertFalse(result['passed'])
        self.assertFalse(result['source_passed'])
        self.assertIn('unstable ttft_ms', result['cases'][1]['error'])
        self.assertEqual(result['cases'][-1]['ratios']['ttft_ms'], 0.85)
        for side in ('current', 'reference'):
            name = f'{side}-state.json'
            self.assertEqual(result['probe_sha256'][name], digest(self.root / name))
        path = self.root / 'current-state.json'
        changed = read(path)
        changed['cases'][-1]['kv'][-1][0] = '0' * 64
        write(path, changed)
        with self.assertRaisesRegex(ValueError, 'Q4 model state differs'):
            verify(self.root, CURRENT, REFERENCE)

    def gguf_fixture(self, *, ordered=False, narrow=False):
        doc = read(self.path)
        doc['code_commits']['reference'] = ORDERED_REFERENCE if ordered else GGML_REFERENCE
        doc['partial_labels'] = GGML_LABEL
        entry = doc['artifacts'][0]
        entry['label'] = GGML_LABEL
        entry['configuration']['profile'] = 'gguf'
        isa = 'Avx512' if ordered and not narrow else 'Avx2'
        for side in ('current', 'reference'):
            path = self.root / f'{side}-state.json'
            write(path, dict(read(path), isa=isa))
        for item in entry['cases']:
            case = item['case']
            old = self.root / case['name']
            case['name'] = case['name'].replace(LABEL, GGML_LABEL)
            old.rename(self.root / case['name'])
            for raw in item['raw']:
                cpu = raw['cpu_execution']
                cpu.pop('packed_q4_prefill', None)
                if raw['label'].startswith('current-') and len(case['tokens']) == 2048:
                    cpu['grouped_gqa_rows'] = 28 * 8
                chunks = (len(case['tokens']) + 127) // 128
                cached = chunks - 1 if raw['label'].startswith('current-') else 0
                for phase, steps in [('prefill', chunks), ('decode', 8)]:
                    cpu['ggml_q4_' + phase] = dict(isa=isa, output_channels=16,
                                                   strict_calls=196 * steps - (5 * cached if phase == 'prefill' else 0),
                                                   vnni_calls=0)
                if (isa == 'Avx2' and case['threads'] == 2 and len(case['tokens']) == 26
                        and raw['label'].startswith('current-')):
                    cpu['ggml_q4_prefill'].update(short_by_weight=137, short_by_column=54)
                path = self.root / case['name'] / raw['report']
                sample = read(path)
                sample['metrics']['cpu_execution'] = cpu
                if ordered:
                    cpu.update(requested_isa=isa, effective_isa=isa,
                               matmul_dispatch=[dict(dtype='Q4_0', layout='output_rows', isa=isa,
                                                     kernel='q4_0_output_dot')])
                    cpu.update(gqa_dispatch(isa, len(case['tokens']), 128, 8, case['threads'],
                                            kv_only=raw['label'].startswith('current-'),
                                            pre_short_wide_reference=raw['label'].startswith('reference-')))
                    sample['metrics']['shared_lm_head_bytes'] = 151936 * 1024 * 4
                    cpu['tied_bf16_bytes'] = 151936 * 1024 * 2
                    for phase, count in [('prefill', 1), ('decode', 8)]:
                        cpu['tied_bf16_' + phase] = dict(kernel='tied_bf16_128', isa=isa, calls=count)
                write(path, sample)
                raw['sha256'] = digest(path)
        write(self.path, doc)
        return doc, entry

    def exp_fixture(self, narrow=False):
        doc, _ = self.gguf_fixture(ordered=True, narrow=narrow)
        doc['code_commits']['reference'] = EXP_REFERENCE
        doc['host_before']['glibc'] = 'glibc 2.43'
        write(self.path, doc)
        scan = self.root.parent / 'exp-scan.log'
        scan.write_text('Checking ordered expf with glibc 2.43\n'
                        'test ordered_exp::tests::scan_avx2_exp_inputs ... ok\n')
        return scan

    def test_exp_pair_needs_matching_scan_and_baseline(self):
        scan = self.exp_fixture()
        with self.assertRaisesRegex(ValueError, 'pre-SwiGLU baseline'):
            verify(self.root, CURRENT, ORDERED_REFERENCE, 'ordered-exp')
        with self.assertRaisesRegex(ValueError, 'scan_ordered_exp_inputs'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')
        scan.write_text(scan.read_text() + 'test ordered_exp::tests::scan_ordered_exp_inputs ... ok\n')
        result = verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')
        self.assertEqual(result['ttft_ratio'], 0.85)
        self.assertEqual(result['exp_scan_sha256'], digest(scan))
        scan.write_text(scan.read_text().replace('2.43', '2.41'))
        with self.assertRaisesRegex(ValueError, 'scan libc differs'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')

    def test_auto_rejects_inline_isa_on_warmup(self):
        self.exp_fixture(narrow=True)
        doc = read(self.path)
        item = doc['artifacts'][0]['cases'][0]
        raw = next(row for row in item['raw'] if row['label'] == 'current-warmup')
        path = self.root / item['case']['name'] / raw['process_report']
        write(path, {**read(path), 'command': ['cli', 'generate', '--cpu-isa=avx2']})
        raw['process_sha256'] = digest(path)
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'automatic pair forced'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')

    def test_forced_avx2_requires_both_clis_and_every_warmup(self):
        self.check_forced_pair('avx2', 'avx512')

    def test_forced_avx512_requires_both_clis_and_every_warmup(self):
        self.check_forced_pair('avx512', 'avx2')

    def check_forced_pair(self, isa, other):
        scan = self.exp_fixture(narrow=isa == 'avx2')
        if isa == 'avx512':
            scan.write_text(scan.read_text() + 'test ordered_exp::tests::scan_ordered_exp_inputs ... ok\n')
        mode = 'ordered-exp-' + isa
        with self.assertRaisesRegex(ValueError, 'selection differs'):
            verify(self.root, CURRENT, EXP_REFERENCE, mode)
        doc = read(self.path)
        doc[isa + '_only'] = True
        entry = doc['artifacts'][0]
        for item in entry['cases']:
            for raw in item['raw']:
                path = self.root / item['case']['name'] / raw['process_report']
                process = read(path)
                process['command'] = ['cli', 'generate', '--cpu-isa', isa]
                write(path, process)
                raw['process_sha256'] = digest(path)
        write(self.path, doc)
        self.assertTrue(verify(self.root, CURRENT, EXP_REFERENCE, mode)['passed'])
        with self.assertRaisesRegex(ValueError, 'selection differs'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')

        doc[other + '_only'] = True
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'selection differs'):
            verify(self.root, CURRENT, EXP_REFERENCE, mode)
        del doc[other + '_only']
        item = entry['cases'][-1]
        for label, flags in [('reference-warmup', []), ('current-2', ['--cpu-isa', other]),
                             ('current-warmup', ['--cpu-isa', other, '--cpu-isa', isa]),
                             ('reference-3', ['--cpu-isa=' + other, '--cpu-isa', isa])]:
            raw = next(r for r in item['raw'] if r['label'] == label)
            path = self.root / item['case']['name'] / raw['process_report']
            original = read(path)
            write(path, {**original, 'command': ['cli', 'generate', *flags]})
            raw['process_sha256'] = digest(path)
            write(self.path, doc)
            with self.assertRaisesRegex(ValueError, isa.upper() + ' command'):
                verify(self.root, CURRENT, EXP_REFERENCE, mode)
            write(path, original)
            raw['process_sha256'] = digest(path)

    def test_forced_avx512_rejects_narrow_execution(self):
        self.exp_fixture(narrow=True)
        doc = read(self.path)
        doc['avx512_only'] = True
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'requested and effective AVX512'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp-avx512')

    def test_forced_avx2_rejects_wide_execution(self):
        scan = self.exp_fixture()
        scan.write_text(scan.read_text() + 'test ordered_exp::tests::scan_ordered_exp_inputs ... ok\n')
        doc = read(self.path)
        doc['avx2_only'] = True
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'requested and effective AVX2'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp-avx2')

    def test_exp_pair_requires_avx2_scan_even_without_avx512(self):
        scan = self.exp_fixture(narrow=True)
        self.assertTrue(verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')['passed'])
        scan.write_text(scan.read_text().replace('... ok', '... ignored'))
        with self.assertRaisesRegex(ValueError, 'scan_avx2_exp_inputs'):
            verify(self.root, CURRENT, EXP_REFERENCE, 'ordered-exp')

    def test_ordered_pair_verifies_both_sides_and_warmups(self):
        with self.assertRaisesRegex(ValueError, 'pre-inline baseline'):
            verify(self.root, CURRENT, GGML_REFERENCE, 'ordered')
        doc, entry = self.gguf_fixture(ordered=True)
        self.assertEqual(verify(self.root, CURRENT, ORDERED_REFERENCE, 'ordered')['ttft_ratio'], 0.85)
        long = entry['cases'][-1]
        for label, key, error in [
            ('reference-warmup', 'gqa_prefill_wide', 'GQA dispatch'),
            ('reference-warmup', 'grouped_gqa_rows', 'grouped F32'),
            ('reference-1', 'grouped_gqa_rows', 'sample identity'),
            ('current-warmup', 'tied_bf16_prefill', 'BF16 head'),
        ]:
            raw = next(r for r in long['raw'] if r['label'] == label)
            path = self.root / long['case']['name'] / raw['report']
            original = read(path)
            cpu = raw['cpu_execution']
            value = cpu.pop(key)
            write(path, dict(original, metrics=dict(original['metrics'], cpu_execution=cpu)))
            raw['sha256'] = digest(path)
            write(self.path, doc)
            with self.assertRaisesRegex(ValueError, error):
                verify(self.root, CURRENT, ORDERED_REFERENCE, 'ordered')
            cpu[key] = value
            write(path, original)
            raw['sha256'] = digest(path)

    def test_strict_ggml_pair_requires_matching_panels_and_baseline(self):
        doc, entry = self.gguf_fixture()
        with self.assertRaisesRegex(ValueError, 'pre-lookup baseline'):
            verify(self.root, CURRENT, REFERENCE, 'ggml')
        with self.assertRaisesRegex(ValueError, 'shard selection'):
            verify(self.root, CURRENT, GGML_REFERENCE, 'q4')
        result = verify(self.root, CURRENT, GGML_REFERENCE, 'ggml')
        self.assertEqual(result['ttft_ratio'], 0.85)
        self.assertEqual(len(result['cases']), 5)
        # A consistent fallback must fail even when all samples agree.
        long = entry['cases'][-1]
        for raw in long['raw']:
            raw['cpu_execution']['ggml_q4_prefill']['strict_calls'] -= 1
            path = self.root / long['case']['name'] / raw['report']
            sample = read(path)
            sample['metrics']['cpu_execution'] = raw['cpu_execution']
            write(path, sample)
            raw['sha256'] = digest(path)
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'strict Q4 panel'):
            verify(self.root, CURRENT, GGML_REFERENCE, 'ggml')

    def test_reject_wrong_or_ambiguous_build_inventory(self):
        original = self.inventory.read_text()
        for sha, message in [('e', 'CLI build'), ('d', 'CLI build'), ('f', 'converter build')]:
            with self.subTest(sha=sha):
                self.inventory.write_text(original.replace(sha * 64, '0' * 64))
                with self.assertRaisesRegex(ValueError, message):
                    verify(self.root, CURRENT, REFERENCE)
        self.inventory.write_text(original + original.splitlines()[1] + '\n')
        with self.assertRaisesRegex(ValueError, 'duplicate build'):
            verify(self.root, CURRENT, REFERENCE)
        self.inventory.unlink()
        with self.assertRaisesRegex(ValueError, 'missing build'):
            verify(self.root, CURRENT, REFERENCE)

    def test_reject_mismatched_states_and_truncated_identical_snapshots(self):
        path = self.root / 'current-state.json'
        current = read(path)
        current['cases'][2]['kv'].pop()
        write(path, current)
        with self.assertRaisesRegex(ValueError, 'state differs'):
            verify(self.root, CURRENT, REFERENCE)
        write(self.root / 'reference-state.json', current)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            verify(self.root, CURRENT, REFERENCE)

    def test_reject_unexecuted_fast_path(self):
        doc = read(self.path)
        case = doc['artifacts'][0]['cases'][-1]
        for raw in case['raw']:
            if raw['label'].startswith('current-'):
                path = self.root / case['case']['name'] / raw['report']
                value = read(path)
                del raw['cpu_execution']['packed_q4_prefill']
                value['metrics']['cpu_execution'] = raw['cpu_execution']
                write(path, value)
                raw['sha256'] = digest(path)
        write(self.path, doc)
        with self.assertRaisesRegex(ValueError, 'tile count'):
            verify(self.root, CURRENT, REFERENCE)

    def test_decode_requires_both_8_and_128_token_pairs_and_actual_dispatch(self):
        import shutil
        import copy
        doc = read(self.path)
        doc['code_commits']['reference'] = DECODE_REFERENCE
        cases = doc['artifacts'][0]['cases']
        steady = copy.deepcopy(cases[-1])
        steady['case']['name'] = LONG + '-steady'
        steady['tokens'] = list(range(128))
        shutil.copytree(self.root / LONG, self.root / (LONG + '-steady'))
        for case in [*cases, steady]:
            n = len(case['case']['tokens'])
            size = len(case['tokens'])
            for raw in case['raw']:
                path = self.root / case['case']['name'] / raw['report']
                sample = read(path)
                cpu = raw['cpu_execution']
                cpu['packed_q4_prefill'] = {'kernel': 'q4_0_native_packed_4x32', 'rows': 4,
                                            'columns': 32, 'tiles': n // 4 * 10752}
                if raw['label'].startswith('current-'):
                    cpu['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=n // 4 * 4 * 28)
                elif n == 2048:
                    cpu['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=47712)
                if raw['label'].startswith('current-'):
                    cpu['gqa_decode'] = dict(kernel='gqa_1x2', isa='Avx2', calls=28*size, query_rows=28*size)
                    sample['metrics']['profile_decode_tokens_per_sec'] = 120
                sample['metrics'].update(cpu_execution=cpu, decode_tokens=size, max_sequence_length=n+size+8)
                write(path, sample)
                raw['sha256'] = digest(path)
                path.with_suffix('.log').write_text('generated_tokens=' + str(case['tokens']))
                raw['stdout_sha256'] = digest(path.with_suffix('.log'))
        write(self.path, doc)
        write(self.root / 'steady.json', steady)
        self.assertTrue(verify(self.root, CURRENT, DECODE_REFERENCE, 'decode')['passed'])
        for raw in steady['raw']:
            if raw['label'].startswith('current-'):
                path = self.root / steady['case']['name'] / raw['report']
                sample = read(path)
                sample['metrics']['profile_decode_tokens_per_sec'] = 119.99
                write(path, sample)
                raw['sha256'] = digest(path)
        write(self.root / 'steady.json', steady)
        with self.assertRaisesRegex(ValueError, 'decode ratio'):
            verify(self.root, CURRENT, DECODE_REFERENCE, 'decode')
        with self.assertRaisesRegex(ValueError, 'post-GQA baseline'):
            verify(self.root, CURRENT, REFERENCE, 'decode')

    def test_gemv_checks_each_projection_and_short_goal(self):
        from q4_prefill import check_dispatch, decode_gate
        cpu = dict(requested_threads=2, effective_threads=2, requested_isa='Avx512', effective_isa='Avx512',
                   matmul_dispatch=[dict(isa='Avx512')],
                   gqa_decode=dict(isa='Avx512', kernel='gqa_1x2', calls=224, query_rows=224),
                   packed_q4_prefill=dict(kernel='q4_0_native_packed_4x32', rows=4, columns=32, tiles=6*10752))
        current = dict(cpu, gqa_prefill_wide=dict(kernel='gqa_8x2', isa='Avx512', query_rows=24*28),
                       packed_q4_decode=dict(isa='Avx512', kernel='q4_0_gemv', calls=1568),
                       shared_f32_decode=dict(isa='Avx2', kernel='shared_f32_gemv', calls=8))
        case = dict(case=dict(tokens=[1]*26), raw=[dict(label='reference-1', cpu_execution=cpu),
                                                   dict(label='current-1', cpu_execution=current)])
        check_dispatch(case, 'gemv')
        current['shared_f32_decode']['calls'] -= 1
        with self.assertRaisesRegex(ValueError, 'shared GEMV'):
            check_dispatch(case, 'gemv')
        ratios = dict(profile_decode_tokens_per_sec=1.15, ttft_ms=1.05, peak_rss_kib=1.05)
        decode_gate(dict(name='short', ratios=ratios), 'gemv')
        ratios['profile_decode_tokens_per_sec'] = 1.149
        with self.assertRaisesRegex(ValueError, 'decode ratio'):
            decode_gate(dict(name='short', ratios=ratios), 'gemv')

    def test_tied_head_requires_exact_reference_calls_and_storage(self):
        from q4_prefill import HEAD_REFERENCE, check_dispatch, check_mode
        check_mode('head', HEAD_REFERENCE)
        with self.assertRaisesRegex(ValueError, 'pre-panel baseline'):
            check_mode('head', REFERENCE)
        for isa in ('Avx2', 'Avx512'):
            cpu = dict(requested_threads=2, effective_threads=2, requested_isa=isa, effective_isa=isa,
                       matmul_dispatch=[dict(isa=isa)],
                       gqa_prefill=dict(isa='Avx2', kernel='gqa_4x2', query_rows=24*28),
                       gqa_decode=dict(isa=isa, kernel='gqa_1x2', calls=224, query_rows=224),
                       packed_q4_decode=dict(isa=isa, kernel='q4_0_gemv', calls=1568),
                       packed_q4_prefill=dict(kernel='q4_0_native_packed_4x32', rows=4, columns=32, tiles=6*10752))
            old = dict(cpu, shared_f32_decode=dict(isa='Avx2', kernel='shared_f32_gemv', calls=8))
            new = dict(cpu, tied_bf16_bytes=151936*1024*2,
                       tied_bf16_prefill=dict(isa=isa, kernel='tied_bf16_128', calls=1),
                       tied_bf16_decode=dict(isa=isa, kernel='tied_bf16_128', calls=8))
            if isa == 'Avx512':
                del new['gqa_prefill']
                new['gqa_prefill_wide'] = dict(isa=isa, kernel='gqa_8x2', query_rows=24*28)
            case = dict(case=dict(tokens=[1]*26), raw=[dict(label='reference-1', cpu_execution=old),
                                                       dict(label='current-1', cpu_execution=new)])
            check_dispatch(case, 'head')
            for wrong in [dict(tied_bf16_bytes=0), dict(tied_bf16_prefill=None),
                          dict(tied_bf16_decode=dict(new['tied_bf16_decode'], calls=7)),
                          dict(shared_f32_decode=old['shared_f32_decode'])]:
                case['raw'][1]['cpu_execution'] = dict(new, **wrong)
                with self.assertRaisesRegex(ValueError, 'tied'):
                    check_dispatch(case, 'head')

    def test_incremental_gqa_requires_post_q4_baseline_and_actual_dispatch(self):
        with self.assertRaisesRegex(ValueError, 'post-Q4 baseline'):
            verify(self.root, CURRENT, REFERENCE, 'gqa')
        doc = read(self.path)
        doc['code_commits']['reference'] = GQA_REFERENCE
        cases = doc['artifacts'][0]['cases']
        expected = {'kernel': 'gqa_4x2', 'isa': 'Avx2', 'query_rows': 2048 * 28}

        def update(case, raw):
            path = self.root / case['case']['name'] / raw['report']
            sample = read(path)
            sample['metrics']['cpu_execution'] = raw['cpu_execution']
            write(path, sample)
            raw['sha256'] = digest(path)

        for case in cases:
            for raw in case['raw']:
                cpu = raw['cpu_execution']
                if raw['label'].startswith('reference-'):
                    cpu['packed_q4_prefill'] = {'kernel': 'q4_0_native_packed_4x32',
                        'rows': 4, 'columns': 32, 'tiles': (len(case['case']['tokens']) // 4) * 10752}
                else:
                    n = len(case['case']['tokens'])
                    cpu['gqa_prefill'] = dict(expected, query_rows=n // 4 * 4 * 28)
                update(case, raw)
        write(self.path, doc)
        self.assertEqual(verify(self.root, CURRENT, GQA_REFERENCE, 'gqa')['mode'], 'gqa')

        # A warmup is excluded from medians but must still run the right kernel.
        for case, label, key, value, error in [
            (cases[-1], 'current-warmup', 'gqa_prefill', None, 'wrong GQA'),
            (cases[-1], 'current-warmup', 'gqa_prefill', dict(expected, query_rows=47711), 'wrong GQA'),
            (cases[-1], 'current-warmup', 'gqa_prefill', dict(expected, isa='Avx512'), 'wrong GQA'),
            (cases[-1], 'reference-warmup', 'gqa_prefill', expected, 'unexpected GQA'),
            (cases[-1], 'reference-warmup', 'packed_q4_prefill', None, 'tile count'),
            (cases[0], 'reference-warmup', 'requested_isa', 'Avx512', 'changed CPU'),
            (cases[0], 'current-warmup', 'matmul_dispatch', [{'isa': 'Scalar'}], 'matrix dispatch'),
            (cases[0], 'current-warmup', 'gqa_prefill', expected, 'wrong GQA'),
        ]:
            with self.subTest(label=label, value=value, key=key):
                raw = next(row for row in case['raw'] if row['label'] == label)
                original = raw['cpu_execution'].copy()
                if value is None:
                    del raw['cpu_execution'][key]
                else:
                    raw['cpu_execution'][key] = value
                update(case, raw)
                write(self.path, doc)
                with self.assertRaisesRegex(ValueError, error):
                    verify(self.root, CURRENT, GQA_REFERENCE, 'gqa')
                raw['cpu_execution'] = original
                update(case, raw)

    def test_mixed_continuation_rejects_old_widths_even_with_the_correct_total(self):
        from q4_prefill import check_dispatch
        cpu = dict(requested_threads=2, effective_threads=2, requested_isa='Avx512', effective_isa='Avx512',
                   matmul_dispatch=[dict(isa='Avx512')],
                   packed_q4_prefill=dict(kernel='q4_0_native_packed_4x32', rows=4, columns=32, tiles=41*10752),
                   gqa_prefill_wide=dict(kernel='gqa_8x2', isa='Avx512', query_rows=160*28),
                   gqa_prefill=dict(kernel='gqa_4x2', isa='Avx2', query_rows=4*28))
        case = dict(case=dict(tokens=[1]*165), raw=[dict(label='current-1', cpu_execution=cpu)])
        check_dispatch(case, 'gqa')
        cpu['gqa_prefill_wide']['query_rows'] = 128*28
        cpu['gqa_prefill']['query_rows'] = 36*28
        with self.assertRaisesRegex(ValueError, 'wrong GQA'):
            check_dispatch(case, 'gqa')

    def test_wide_prefill_counts_every_row_and_rejects_double_counting(self):
        from q4_prefill import check_dispatch
        cpu = dict(requested_threads=2, effective_threads=2, requested_isa='Avx512', effective_isa='Avx512',
                   matmul_dispatch=[dict(isa='Avx512')],
                   packed_q4_prefill=dict(kernel='q4_0_native_packed_4x32', rows=4, columns=32, tiles=512*10752),
                   gqa_prefill_wide=dict(kernel='gqa_8x2', isa='Avx512', query_rows=2048*28))
        case = dict(case=dict(tokens=[1]*2048), raw=[dict(label='current-1', cpu_execution=cpu)])
        check_dispatch(case, 'gqa')
        cpu['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=128*28)
        with self.assertRaisesRegex(ValueError, 'unexpected GQA'):
            check_dispatch(case, 'gqa')
