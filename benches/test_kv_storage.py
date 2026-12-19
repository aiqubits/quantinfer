import copy
import json
from pathlib import Path
import unittest

from kv_storage import compare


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
