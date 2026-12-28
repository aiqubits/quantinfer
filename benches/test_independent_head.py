import copy
import unittest

from independent_head import METRICS, PAIRS, TINY_QIF_SHA256, require_tinyllama, summarize


def pair():
    cpu = dict(requested_isa='Avx2', effective_isa='Avx2', requested_threads=2, effective_threads=2)
    baseline = dict(tokens=list(range(8)), cached_pages_before_launch=0, steal_fraction=.01,
                    metrics=dict(cpu_execution=cpu, resident_weight_estimate_bytes=200, shared_lm_head_bytes=0,
                                 decode_tokens=8, kv_cache_dtype='f32', kv_cache_bytes=256,
                                 prefill_chunk_size=26, max_sequence_length=64,
                                 **dict.fromkeys(METRICS, 10)))
    candidate = copy.deepcopy(baseline)
    candidate['metrics']['resident_weight_estimate_bytes'] = 175
    c = candidate['metrics']['cpu_execution']
    c['independent_bf16_bytes'] = 25
    for stage, count in [('prefill', 1), ('decode', 8)]:
        c['independent_bf16_' + stage] = dict(isa='Avx2', kernel='independent_bf16_128', calls=count)
    return {role: [copy.deepcopy(row) for _ in range(1 + PAIRS)]
            for role, row in [('baseline', baseline), ('candidate', candidate)]}


class HeadTests(unittest.TestCase):
    def test_pinned_head_requires_exact_panel_size_and_stable_resident_reduction(self):
        summary = summarize(pair())
        summary['saved_weight_bytes'] = 131072000
        summary['candidate_over_baseline']['resident_rss_kib_after_load'] = .90
        report = dict(model_sha256=TINY_QIF_SHA256, summary=summary)
        require_tinyllama(report)
        for patch in [dict(saved_weight_bytes=0), dict(stable_cold_samples=False),
                      dict(candidate_over_baseline=dict(resident_rss_kib_after_load=1.0))]:
            with self.assertRaises(ValueError):
                require_tinyllama(dict(report, summary=dict(summary, **patch)))
        with self.assertRaisesRegex(ValueError, 'digest'):
            require_tinyllama(dict(report, model_sha256='bad'))

    def test_noisy_or_cached_samples_do_not_qualify_as_cold(self):
        data = pair()
        data['candidate'][0]['metrics']['model_load_ms'] = 1000
        self.assertTrue(summarize(data)['stable_cold_samples'])
        self.assertEqual(summarize(data)['saved_weight_bytes'], 25)
        for change in [dict(cached_pages_before_launch=1), dict(steal_fraction=.02)]:
            data = pair()
            data['candidate'][1].update(change)
            self.assertFalse(summarize(data)['stable_cold_samples'])
        data = pair()
        data['baseline'][1]['metrics']['model_load_ms'] = 13
        self.assertFalse(summarize(data)['stable_cold_samples'])

    def test_missing_head_changes_and_dispatch_fail(self):
        for key in ['tokens', 'resident_weight_estimate_bytes', 'independent_bf16_decode',
                    'independent_bf16_prefill', 'tied_bf16_bytes', 'effective_threads',
                    'decode_tokens', 'shared_lm_head_bytes', 'kv_cache_bytes', 'prefill_chunk_size']:
            data = pair()
            row = data['candidate'][-1]
            if key == 'tokens':
                row[key][0] += 1
            elif key in row['metrics']:
                row['metrics'][key] += 1
            else:
                row['metrics']['cpu_execution'][key] = 1
            with self.assertRaises(ValueError):
                summarize(data)
