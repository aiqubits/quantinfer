"""The prefill goal supplements the full matrix without changing its baseline."""
from pathlib import Path
import tempfile
import unittest

from q4_prefill import LABEL, verify
from test_workload_matrix import CURRENT, REFERENCE, fixture, write
from workload import digest
from workload_matrix import read


class PrefillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = fixture(Path(temp.name))['baseline']
        self.root = self.path.parent
        doc = read(self.path)
        entry = next(a for a in doc['artifacts'] if a['label'] == LABEL)
        doc.update(partial_labels=LABEL, artifacts=[entry])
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
