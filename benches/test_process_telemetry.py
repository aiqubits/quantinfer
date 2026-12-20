"""Resource observations remain honest for real children and nested CPU quotas."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from process_telemetry import cgroup_deltas, cgroup_snapshot, run_profiled


class CgroupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.mount = self.root / 'cpu groups'
        self.leaf = self.mount / 'project/leaf'
        self.leaf.mkdir(parents=True)
        self.membership = self.root / 'cgroup'
        self.membership.write_text('0::/tenants/project/leaf\n')
        self.mountinfo = self.root / 'mountinfo'
        escaped = str(self.mount).replace(' ', r'\040')
        self.mountinfo.write_text(f'1 0 0:1 /tenants {escaped} rw - cgroup2 cgroup rw\n')
        for directory in [self.mount, self.mount / 'project', self.leaf]:
            (directory / 'cpu.max').write_text('max 100000')
            (directory / 'cpu.stat').write_text('usage_usec 100\nnr_throttled 2\nthrottled_usec 3\n')
            (directory / 'cpu.pressure').write_text('some avg10=0.00 avg60=0.00 avg300=0.00 total=0')
        (self.mount / 'project/cpu.max').write_text('10000 20000')

    def snapshot(self):
        return cgroup_snapshot(self.membership, self.mountinfo)

    def test_nested_membership_keeps_parent_quota_and_decodes_mount_escapes(self):
        before = self.snapshot()
        self.assertEqual(before['status'], 'observed')
        self.assertEqual([g['directory'] for g in before['groups']],
                         list(map(str, [self.leaf, self.leaf.parent, self.mount])))
        self.assertEqual(before['groups'][1]['cpu.max'], '10000 20000')
        (self.leaf / 'cpu.stat').write_text('usage_usec 170\nnr_throttled 4\nthrottled_usec 8\n')
        delta = cgroup_deltas(before, self.snapshot())
        self.assertEqual(delta['groups'][0]['cpu.stat'],
                         {'usage_usec': 70, 'nr_throttled': 2, 'throttled_usec': 5})
        self.assertEqual(delta['groups'][1]['cpu.stat']['usage_usec'], 0)

    def test_broader_mount_retains_visible_ancestors_above_a_bind_mount(self):
        with self.mountinfo.open('a') as stream:
            stream.write(f'2 0 0:1 /tenants/project/leaf {self.root}/bound rw - cgroup2 cgroup rw\n')
        self.assertEqual(self.snapshot()['mount_root'], '/tenants')
        self.assertEqual(len(self.snapshot()['groups']), 3)

    def test_unavailable_counters_are_not_reported_as_zero(self):
        before = self.snapshot()
        (self.leaf / 'cpu.stat').unlink()
        after = self.snapshot()
        self.assertIsNone(after['groups'][0]['cpu.stat'])
        self.assertIn('cpu.stat', after['groups'][0]['errors'])
        self.assertIsNone(cgroup_deltas(before, after)['groups'][0]['cpu.stat'])
        self.membership.write_text('2:cpu:/legacy\n')
        self.assertEqual(self.snapshot()['status'], 'unavailable')

    def test_changes_and_counter_resets_are_not_subtracted(self):
        before = self.snapshot()
        for mutation in ('membership', 'quota', 'reset', 'ancestry'):
            after = copy.deepcopy(before)
            if mutation == 'membership':
                after['membership'] = '/other'
            elif mutation == 'quota':
                after['groups'][0]['cpu.max'] = '20000 100000'
            elif mutation == 'reset':
                after['groups'][0]['cpu.stat']['usage_usec'] = 99
            else:
                after['groups'].pop()
            delta = cgroup_deltas(before, after)
            self.assertTrue(delta['status'] == 'unavailable' or delta['groups'][0]['cpu.stat'] is None,
                            mutation)


@unittest.skipUnless(hasattr(os, 'sched_getaffinity'), 'Linux CPU affinity')
class ChildTests(unittest.TestCase):
    def test_real_child_cpu_is_not_cumulative_and_waiting_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cpus = [min(os.sched_getaffinity(0))]
            scripts = [
                'import time; end=time.process_time()+0.10\nwhile time.process_time()<end: pass',
                'import os,time; print(sorted(os.sched_getaffinity(0))); time.sleep(0.08)',
            ]
            observations = []
            for index, script in enumerate(scripts):
                path = root / f'{index}.json'
                with (root / f'{index}.log').open('w') as stream:
                    run_profiled([sys.executable, '-c', script], stdout=stream, cpus=cpus,
                                 report_path=path, binding={'label': str(index)}, timeout=10)
                observations.append(json.loads(path.read_text()))
            busy, sleeping = observations
            cpu = lambda r: sum(r['child_resources'][k] for k in ('user_seconds', 'system_seconds'))
            self.assertGreaterEqual(cpu(busy), 0.10)
            self.assertLess(cpu(sleeping), cpu(busy))
            self.assertGreaterEqual(sleeping['wall_seconds'], 0.08)
            self.assertEqual((root / '1.log').read_text().strip(), str(cpus))
            for report in observations:
                self.assertEqual((report['outcome'], report['returncode']), ('success', 0))
                self.assertTrue(all(v >= 0 for v in report['child_resources'].values()))
                self.assertNotIn('peak_rss', report['child_resources'])  # A cumulative maximum is not a delta.

    def test_failure_and_timeout_keep_observations_and_propagate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cpus = [min(os.sched_getaffinity(0))]
            for name, script, timeout, error in [
                ('nonzero', 'print("failed child",flush=True); raise SystemExit(7)', 10,
                 subprocess.CalledProcessError),
                ('timeout', 'import time; time.sleep(60)', 0.1, subprocess.TimeoutExpired),
            ]:
                path = root / f'{name}.json'
                with (root / f'{name}.log').open('w') as stream, self.assertRaises(error):
                    run_profiled([sys.executable, '-c', script], stdout=stream, cpus=cpus,
                                 report_path=path, binding={'label': name}, timeout=timeout)
                report = json.loads(path.read_text())
                self.assertEqual(report['outcome'], 'nonzero_exit' if name == 'nonzero' else 'timeout')
                self.assertEqual(report['returncode'], 7 if name == 'nonzero' else None)
                self.assertGreater(report['wall_seconds'], 0)
            self.assertIn('failed child', (root / 'nonzero.log').read_text())


if __name__ == '__main__':
    unittest.main()
