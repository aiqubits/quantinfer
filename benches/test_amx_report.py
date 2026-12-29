import unittest

from amx_report import measurements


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

    def test_invalid_samples_fail_even_when_fallback_is_allowed(self):
        row = sample(1)
        for bad in [row + '\n' + row, row + '\nAMX QKV threads=1 skipped because worker support is incomplete',
                    row.replace('threads=1', 'threads=3'), row.replace('panels=24', 'panels=2'),
                    row.replace('pairs=9', 'pairs=8'), row.replace('20]', '20, 20]'),
                    row.replace(', 30]', ']'), row.replace('30]', '0]'), row.replace('30]', '-1]'),
                    row.replace('30]', 'true]'), row.replace('30]', '30.0]')]:
            with self.subTest(record=bad), self.assertRaises(ValueError):
                measurements(bad)
