import unittest

from amx_report import NATIVE_DISPATCH, measurements, native_evidence, replay_native


def sample(threads):
    return (f'AMX QKV threads={threads} panels=24 pairs=9 '
            'vnni_ns=[10, 40, 10, 40, 10, 40, 10, 40, 20] '
            'amx_ns=[9, 36, 9, 36, 11, 50, 11, 36, 30]')


class AmxReportTests(unittest.TestCase):
    def test_pair_before_taking_medians(self):
        log = '\n'.join(['running 2 tests', sample(2), sample(1)])
        self.assertEqual(measurements(log, require_native=True),
                         {1: (20, 30, 0.9, 5), 2: (20, 30, 0.9, 5)})

    def test_fallback_and_partial_coverage_are_explicit(self):
        skip = 'AMX QKV threads=2 skipped because worker support is incomplete'
        for log in ['', skip, sample(1), sample(1) + '\n' + skip]:
            with self.subTest(log=log):
                self.assertNotIn(2, measurements(log))
                with self.assertRaises(ValueError):
                    measurements(log, require_native=True)

    def test_native_archive_binds_dispatch_and_raw_pairs_to_the_cli_host(self):
        import json
        from copy import deepcopy

        log = '\n'.join(['build output', *NATIVE_DISPATCH, sample(1), sample(2)])
        host = dict(cpu_model='test cpu', kernel='linux', architecture='x86_64',
                    glibc='glibc 2.41', affinity=[0, 1, 2, 3])
        comparison = dict(source_commit='a' * 40, dtype='q4_0', require_amx=True,
                          activation={'mode': 'q8_vnni'}, host=dict(host, affinity=[0, 2]))
        record = native_evidence(log, comparison['source_commit'], host)
        self.assertNotIn('build output', record['records'])
        self.assertEqual(replay_native(json.loads(json.dumps(record)), comparison),
                         measurements(log, require_native=True))
        for index, change in enumerate((
                lambda a, c: a['records'].pop(),
                lambda a, c: a['records'].pop(0),
                lambda a, c: a['records'].append(NATIVE_DISPATCH[1]),
                lambda a, c: a['records'].append('AMX group threads=1 panels=0 vnni_calls=3'),
                lambda a, c: a['records'].append('extra line'),
                lambda a, c: a.update(source_commit='b' * 40),
                lambda a, c: c.update(require_amx=False),
                lambda a, c: c.update(dtype='q5_k'),
                lambda a, c: c['activation'].update(mode='strict'),
                lambda a, c: c['host'].update(kernel='different'),
                lambda a, c: c['host'].update(cpu_model='other'),
                lambda a, c: c['host'].update(affinity=[1, 5]),
                lambda a, c: c['host'].update(affinity=[0, 0]),
                lambda a, c: a['host'].update(affinity=[0, True, 2]),
                lambda a, c: a['host'].update(affinity=[0]),
        )):
            with self.subTest(change=index), self.assertRaises(ValueError):
                a, c = deepcopy(record), deepcopy(comparison)
                change(a, c)
                replay_native(a, c)

    def test_live_archive_and_offline_cli_replay_use_the_same_samples(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from amx_report import main

        host = dict(cpu_model='probe cpu', kernel='linux', architecture='x86_64',
                    glibc='glibc 2.41', affinity=[0, 1, 2, 3])
        with tempfile.TemporaryDirectory() as tmp:
            log, archive, report = [Path(tmp) / name for name in ('log', 'amx.json', 'comparison.json')]
            log.write_text('\n'.join([*NATIVE_DISPATCH, sample(2), sample(1)]))
            report.write_text(json.dumps(dict(source_commit='a' * 40, require_amx=True, dtype='q4_0',
                                               activation={'mode': 'q8_vnni'}, host=dict(host, affinity=[0, 2]))))
            capture = ['probe', str(log), '--require-native', '--current-host', '--archive', str(archive)]
            live, replay = io.StringIO(), io.StringIO()
            with (patch('sys.argv', capture), patch.dict('os.environ', GITHUB_SHA='a' * 40),
                  patch('amx_report.host_report', return_value=host),
                  patch('os.sched_getaffinity', return_value={0, 1, 2, 3}, create=True),
                  contextlib.redirect_stdout(live)):
                main()
            with (patch('sys.argv', ['probe', str(archive), '--comparison', str(report)]),
                  patch('amx_report.host_report', side_effect=AssertionError),
                  contextlib.redirect_stdout(replay)):
                main()
            self.assertIn('probe cpu', live.getvalue())
            self.assertEqual(live.getvalue(), replay.getvalue())

    def test_invalid_samples_fail_even_when_fallback_is_allowed(self):
        row = sample(1)
        for bad in [row + '\n' + row, row + '\nAMX QKV threads=1 skipped because worker support is incomplete',
                    row.replace('threads=1', 'threads=3'), row.replace('panels=24', 'panels=2'),
                    row.replace('pairs=9', 'pairs=8'), row.replace('20]', '20, 20]'),
                    row.replace(', 30]', ']'), row.replace('30]', '0]'), row.replace('30]', '-1]'),
                    row.replace('30]', 'true]'), row.replace('30]', '30.0]')]:
            with self.subTest(record=bad), self.assertRaises(ValueError):
                measurements(bad)
