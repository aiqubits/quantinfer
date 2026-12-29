import copy
import json
from pathlib import Path
import unittest

from kv_storage import check_isa, compare


class KvStorageGateTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((Path(__file__).parents[1] / 'tests/fixtures/qwen3-kv/protocol.json').read_text())
        self.rows = {}
        for dtype in ('f32', 'f16'):
            metrics = {key: 10.0 for key in ('model_load_ms','prefill_ms','ttft_ms','profile_decode_ms','profile_decode_tokens_per_sec')}
            metrics.update(kv_cache_dtype=dtype, cpu_execution={'requested_threads':1,'effective_threads':1,'matmul_dispatch':[{'isa':'Scalar'}]}, max_sequence_length=2052,
                           prefill_chunk_size=32, kv_cache_bytes=1000 if dtype=='f32' else 500,
                           kv_cache_allocated_bytes=1000 if dtype=='f32' else 500,
                           kv_cache_capacity_bytes=1000 if dtype=='f32' else 500, workspace_allocated_bytes=20,
                           peak_rss_kib=1000, resident_rss_kib=1000 if dtype=='f32' else 900)
            self.rows[dtype] = [{'tokens':[1,2,3,4], 'metrics':copy.deepcopy(metrics)} for _ in range(3)]

    def test_complete_bounded_sample_passes(self):
        self.assertTrue(compare(self.rows, self.protocol)['passed'])

    def test_pinned_avx2_pair_requires_matching_kernels_and_bounded_scratch(self):
        for kind, samples in self.rows.items():
            for row in samples:
                metrics = row['metrics']
                cpu = metrics['cpu_execution']
                cpu.update(requested_isa='Avx2', effective_isa='Avx2',
                           tied_bf16_prefill=dict(isa='Avx2'), tied_bf16_decode=dict(isa='Avx2'),
                           gqa_prefill=dict(isa='Avx2', kernel='gqa_4x2', query_rows=2048 * 28),
                           gqa_decode=dict(isa='Avx2', kernel='gqa_1x2', calls=112, query_rows=112))
                cpu['matmul_dispatch'].append(dict(isa='Avx2', dtype='F32', layout='row_major'))
                if kind == 'f32':
                    cpu['grouped_gqa_rows'] = 112
                metrics['prefill_workspace_allocated_bytes'] = 2048 * 8 * 4
        self.assertTrue(compare(self.rows, self.protocol, cpu_isa='avx2')['passed'])
        with self.assertRaises(ValueError):
            compare(self.rows, self.protocol, cpu_isa='avx512')
        self.rows['f16'][2]['metrics']['prefill_workspace_allocated_bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'workspace'):
            compare(self.rows, self.protocol, cpu_isa='avx2')

    def test_pin_rejects_unexpected_dispatch_even_in_an_individual_warmup(self):
        cpu = dict(requested_isa='Avx512', effective_isa='Avx512',
                   matmul_dispatch=[dict(isa='Avx512', dtype='F32', layout='row_major')],
                   tied_bf16_prefill=dict(isa='Avx512'), tied_bf16_decode=dict(isa='Avx512'),
                   gqa_prefill=dict(isa='Avx2'), gqa_decode=dict(isa='Avx512'))
        check_isa(cpu, 'avx512')
        for field, value in (('requested_isa', 'Avx2'), ('effective_isa', 'Scalar'),
                             ('matmul_dispatch', [dict(isa='Avx2')]),
                             ('tied_bf16_decode', dict(isa='Avx2')),
                             ('gqa_prefill_wide', dict(isa='Avx2')), ('gqa_prefill', None),
                             ('gqa_decode', None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_isa(dict(cpu, **{field: value}), 'avx512')

    def test_only_expected_attention_coverage_may_differ(self):
        for kind, group in self.rows.items():
            for row in group:
                count = 2048
                row['metrics']['cpu_execution'].update(effective_isa='Avx512',
                    gqa_prefill_wide=dict(kernel='gqa_8x2', isa='Avx512', query_rows=count*28),
                    gqa_decode=dict(kernel='gqa_1x2', isa='Avx512', calls=112, query_rows=112))
                cpu = row['metrics']['cpu_execution']
                if kind == 'f32':
                    cpu['grouped_gqa_rows'] = 112
                else:
                    row['metrics']['prefill_workspace_allocated_bytes'] = 2048 * 16 * 4
        self.assertTrue(compare(self.rows, self.protocol)['passed'])
        # Both the former 96-row narrow prefix and a complete fallback
        # preserve the total count while selecting the wrong kernels.
        for narrow in (96, 2048):
            bad = copy.deepcopy(self.rows)
            cpu = bad['f32'][0]['metrics']['cpu_execution']
            cpu['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=narrow * 28)
            cpu['gqa_prefill_wide']['query_rows'] = (2048 - narrow) * 28
            with self.assertRaises(ValueError):
                compare(bad, self.protocol)
        for size in [None, 0, 2048 * 16 * 4 + 1]:
            bad = copy.deepcopy(self.rows)
            bad['f16'][0]['metrics']['prefill_workspace_allocated_bytes'] = size
            with self.assertRaisesRegex(ValueError, 'wide F16 prefill workspace'):
                compare(bad, self.protocol)
        for kind, count in [('f32', 111), ('f16', 112), ('f32', 0)]:
            bad = copy.deepcopy(self.rows)
            bad[kind][0]['metrics']['cpu_execution']['grouped_gqa_rows'] = count
            with self.assertRaises(ValueError):
                compare(bad, self.protocol)
        self.rows['f16'][1]['metrics']['cpu_execution']['gqa_prefill_wide']['query_rows'] -= 4
        with self.assertRaises(ValueError):
            compare(self.rows, self.protocol)

    def test_avx512_uses_narrow_tiles_for_unaligned_tail(self):
        self.protocol['prefill_chunk_tokens'] = 128
        self.protocol['long_prompt_tokens'] = 159
        for kind, samples in self.rows.items():
            for sample in samples:
                sample['metrics'].update(max_sequence_length=163, prefill_chunk_size=128,
                                         prefill_workspace_allocated_bytes=128 * 16 * 4)
                cpu = sample['metrics']['cpu_execution']
                cpu.update(effective_isa='Avx512',
                           gqa_decode=dict(kernel='gqa_1x2', isa='Avx512', calls=112, query_rows=112),
                           gqa_prefill=dict(kernel='gqa_4x2', isa='Avx2',
                                            query_rows=28 * 28))
                cpu['gqa_prefill_wide'] = dict(kernel='gqa_8x2', isa='Avx512', query_rows=128 * 28)
        self.assertTrue(compare(self.rows, self.protocol)['passed'])
        self.rows['f32'][0]['metrics']['cpu_execution']['gqa_prefill_wide']['query_rows'] -= 28
        with self.assertRaises(ValueError):
            compare(self.rows, self.protocol)

    def test_q8_wide_rows_require_the_correct_stride_and_score_budget(self):
        protocol = json.loads((Path(__file__).parents[1] / 'tests/fixtures/qwen3-kv/q8_0.json').read_text())
        self.rows['q8_0'] = self.rows.pop('f16')
        for kind, samples in self.rows.items():
            compact = kind == 'q8_0'
            for sample in samples:
                m = sample['metrics']
                m.update(kv_cache_dtype=kind, prefill_workspace_allocated_bytes=2048 * 16 * 4)
                for field in ('kv_cache_bytes', 'kv_cache_allocated_bytes', 'kv_cache_capacity_bytes'):
                    m[field] = 900 if compact else 3200
                cpu = m['cpu_execution']
                cpu.update(effective_isa='Avx512',
                           gqa_decode=dict(kernel='gqa_1x2', isa='Avx512', calls=112, query_rows=112))
                cpu['gqa_prefill_wide'] = dict(kernel='gqa_8x2', isa='Avx512', query_rows=2048 * 28)
                if not compact:
                    cpu['grouped_gqa_rows'] = 112
        self.assertTrue(compare(self.rows, protocol)['passed'])
        self.rows['q8_0'][0]['metrics']['prefill_workspace_allocated_bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'wide Q8_0 prefill workspace'):
            compare(self.rows, protocol)

    def test_missing_pair_rejected(self):
        self.rows['f16'].pop()
        with self.assertRaises(ValueError): compare(self.rows, self.protocol)

    def test_changed_cpu_configuration_rejected(self):
        self.rows['f16'][1]['metrics']['cpu_execution']['effective_threads']=2
        with self.assertRaises(ValueError): compare(self.rows, self.protocol)

    def test_missing_dispatch_information_rejected(self):
        for dtype in self.rows:
            for row in self.rows[dtype]:row['metrics']['cpu_execution']=None
        with self.assertRaises(ValueError): compare(self.rows,self.protocol)

    def test_float_sized_payload_must_not_masquerade_as_half(self):
        self.rows['f16'][1]['metrics']['kv_cache_allocated_bytes']=1000
        self.assertFalse(compare(self.rows, self.protocol)['passed'])

    def test_native_q8_capacity_includes_scale_and_workspace(self):
        q8 = json.loads((Path(__file__).parents[1] / 'tests/fixtures/qwen3-kv/q8_0.json').read_text())
        with self.assertRaises(ValueError):
            compare(self.rows, q8)
        self.rows['q8_0'] = self.rows.pop('f16')
        for dtype, group in self.rows.items():
            for sample in group:
                m = sample['metrics']
                m['kv_cache_dtype'] = dtype
                for field in ('kv_cache_bytes', 'kv_cache_allocated_bytes', 'kv_cache_capacity_bytes'):
                    m[field] = 1024 if dtype == 'f32' else 288
        self.assertTrue(compare(self.rows, q8)['passed'])
        for field, wrong in [('kv_cache_bytes', 256), ('kv_cache_capacity_bytes', 512),
                             ('kv_cache_allocated_bytes', 256), ('workspace_allocated_bytes', 100)]:
            bad = copy.deepcopy(self.rows)
            bad['q8_0'][1]['metrics'][field] = wrong
            self.assertFalse(compare(bad, q8)['passed'])
        with self.assertRaises(ValueError):
            compare(self.rows, self.protocol)

    def test_decode_workspace_is_not_omitted(self):
        for row in self.rows['f16']:row['metrics']['workspace_allocated_bytes']=200
        self.assertFalse(compare(self.rows, self.protocol)['passed'])

    def test_unstable_or_slow_samples_are_not_dropped(self):
        self.rows['f16'][1]['metrics']['prefill_ms']=30
        result=compare(self.rows,self.protocol)
        self.assertFalse(result['passed'])
        self.assertIn('f16: unstable prefill_ms',result['failures'])

    def test_resident_rss_must_actually_improve(self):
        for row in self.rows['f16']:row['metrics']['resident_rss_kib']=1000
        self.assertFalse(compare(self.rows,self.protocol)['passed'])


if __name__=='__main__':unittest.main()
