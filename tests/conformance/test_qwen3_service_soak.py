"""Offline checks for paired dense and paged service acceptance."""
import unittest

from numa_service import client_latency
from qwen3_service_soak import compare_paged, page_options, replica_plan


def sample(page, rounds=10, seconds=1., latency=100.):
    report = {
        "rounds": rounds, "kv_page_tokens": page, "seconds": rounds * seconds,
        "requests": rounds * 4, "disconnects": rounds, "concurrency": 4,
        "warm_rss_kib": 1024, "final_rss_kib": 1024,
        "maximum_final_rss_kib": 1024 * 1.10 + 32 * 1024,
        "all_reservations_drained": True, "rss_gate_passed": True,
        "samples": [{"round": i + 1, "elapsed_seconds": seconds, "memory": {"VmRSS": 1024},
                     "metrics": {"quantinfer_requests_total": 4 * (i + 1),
                                 "quantinfer_requests_finished_total": 4 * (i + 1),
                                 "quantinfer_requests_rejected_total": 0,
                                 "quantinfer_generated_tokens_total": 26 * (i + 1),
                                 "quantinfer_batched_forward_steps_total": 8 * (i + 1),
                                 "quantinfer_batched_sequences_total": 26 * (i + 1),
                                 "quantinfer_paged_gqa_rows_total": (i + 1) * 28 if page else 0,
                                 "quantinfer_online_gqa_rows_total": 0}}
                    for i in range(rounds)],
        "complete_streams": [{"case": ("english", "chinese_history", "thinking")[(i + j) % 3],
                              "ttft_ms": latency, "tpot_ms": latency, "duration_ms": 950.}
                             for i in range(rounds) for j in (1, 2)],
    }
    report["client_latency"] = client_latency(report["complete_streams"])
    return report


class ServicePair(unittest.TestCase):
    def test_both_phases_must_meet_the_requested_duration_and_rounds(self):
        for side in (0, 1):
            pair = [sample(0, rounds=12), sample(32, rounds=12)]
            pair[side] = sample(32 * side, rounds=11)
            compare_paged(*pair, duration_seconds=11, minimum_rounds=11)
            with self.assertRaisesRegex(ValueError, "requested duration"):
                compare_paged(*pair, duration_seconds=12)
            with self.assertRaisesRegex(ValueError, "incomplete service soak"):
                compare_paged(*pair, minimum_rounds=12)

    def test_replay_rejects_invalid_service_targets(self):
        for key, value in [("duration_seconds", True), ("duration_seconds", 0),
                           ("duration_seconds", 3601), ("minimum_rounds", 9),
                           ("minimum_rounds", 10.0)]:
            with self.assertRaisesRegex(ValueError, "measurement targets"):
                compare_paged(sample(0), sample(32), **{key: value})

    def test_both_controls_require_ordered_attention(self):
        for side in (0, 1):
            for rows in (None, 8):
                pair = [sample(0), sample(16)]
                metrics = pair[side]["samples"][-1]["metrics"]
                if rows is None:
                    del metrics["quantinfer_online_gqa_rows_total"]
                else:
                    metrics["quantinfer_online_gqa_rows_total"] = rows
                with self.assertRaisesRegex(ValueError, "online attention"):
                    compare_paged(*pair)

    def test_common_work_and_boundaries(self):
        self.assertFalse(page_options(0))
        self.assertEqual(page_options(16), ("--kv-page-tokens", "16"))
        report = compare_paged(sample(0, 11), sample(16, latency=115.))
        self.assertTrue(report["passed"])
        self.assertEqual(report["rounds"], 10)
        self.assertEqual(report["dense"]["delivered_tokens_per_second"], 25.)
        self.assertFalse(compare_paged(sample(0), sample(16, seconds=1.12))["passed"])
        for key in ("ttft_ms", "tpot_ms"):
            slow = sample(16)
            for row in slow["complete_streams"][-2:]:
                row[key] = 115.01
            slow["client_latency"] = client_latency(slow["complete_streams"])
            self.assertFalse(compare_paged(sample(0), slow)["passed"])

    def test_round_work_counts_disconnect_races_and_rejects_invalid_deltas(self):
        from numa_service import round_work
        previous = (26, 8, 26)

        def state(tokens, steps, sequences):
            return dict(quantinfer_generated_tokens_total=tokens,
                        quantinfer_batched_forward_steps_total=steps,
                        quantinfer_batched_sequences_total=sequences)

        for delta in ((25, 0, 0), (25, 8, 16), (32, 8, 32)):
            end = tuple(a + b for a, b in zip(previous, delta))
            self.assertEqual(round_work(state(*end), previous), end)
        for delta in ((24, 8, 24), (33, 8, 32), (26, -1, 0), (26, 0, -1),
                      (26, 1, 1), (26, 1, 5), (26, 8, 27), (26, 0, 4)):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                round_work(state(*(a + b for a, b in zip(previous, delta))), previous)
        for key in state(*previous):
            for value in (True, None, 26.0):
                counters = state(52, 16, 52)
                counters[key] = value
                with self.assertRaisesRegex(ValueError, "counter"):
                    round_work(counters, previous)

    def test_unpaired_batching_cannot_qualify_a_serial_prefix(self):
        from numa_service import validate_soak
        for side in (0, 1):
            pair = [sample(0, 11 if side == 0 else 10), sample(16, 11 if side else 10)]
            rows = pair[side]["samples"]
            for row in rows:
                row["metrics"].update(quantinfer_batched_forward_steps_total=0,
                                      quantinfer_batched_sequences_total=0)
            with self.assertRaisesRegex(ValueError, "no batched"):
                validate_soak(pair[side])
            rows[-1]["metrics"].update(quantinfer_batched_forward_steps_total=8,
                                       quantinfer_batched_sequences_total=26)
            validate_soak(pair[side])
            with self.assertRaisesRegex(ValueError, "no batched"):
                compare_paged(*pair)

    def test_missing_or_wrong_dispatch_fails(self):
        for a, b in [(0, 0), (16, 32)]:
            with self.assertRaises(ValueError):
                compare_paged(sample(a), sample(b))
        missing = sample(16)
        missing["samples"][-1]["metrics"]["quantinfer_paged_gqa_rows_total"] = 0
        with self.assertRaises(ValueError):
            compare_paged(sample(0), missing)

    def test_unpaired_suffix_is_validated_but_excluded_from_ratios(self):
        for side in (0, 1):
            def reports():
                return [sample(0, 11 if side == 0 else 10), sample(32, 11 if side == 1 else 10)]

            pair = reports()
            extra = pair[side]
            extra["seconds"] += 14
            extra["samples"][-1]["elapsed_seconds"] = 15
            for stream in extra["complete_streams"][-2:]:
                stream.update(ttft_ms=3000, duration_ms=4000)
            extra["client_latency"] = client_latency(extra["complete_streams"])
            self.assertEqual(set(compare_paged(*pair)["ratios"].values()), {1.})
            for mutation, change in enumerate((
                lambda a: a["samples"].pop(),
                lambda a: a["client_latency"]["duration_ms"].update(p99=10),
                lambda a: a["complete_streams"].pop(),
                lambda a: a["complete_streams"][-1].update(case="wrong"),
                lambda a: a["complete_streams"][-1].update(ttft_ms=float("nan")),
                lambda a: a["complete_streams"][-1].update(duration_ms=10),
                lambda a: a["complete_streams"][-1].update(duration_ms=1500),
                lambda a: a["samples"][-1].update(elapsed_seconds=-1),
                lambda a: a["samples"][-1].update(round=10),
                lambda a: a["samples"][-1]["metrics"].update(quantinfer_requests_finished_total=40),
                lambda a: a["samples"][-1]["metrics"].update(quantinfer_online_gqa_rows_total=1),
                lambda a: a["samples"][-1]["metrics"].update(quantinfer_paged_gqa_rows_total=float("nan")),
                lambda a: a.update(seconds=10),
                lambda a: a.update(requests=40),
                lambda a: a.update(disconnects=9),
                lambda a: a.update(all_reservations_drained=False),
                lambda a: a.update(rss_gate_passed=False),
                lambda a: a.update(final_rss_kib=999),
                lambda a: a.update(kv_page_tokens=-16),
            )):
                with self.subTest(side=side, mutation=mutation):
                    pair = reports()
                    change(pair[side])
                    with self.assertRaises(ValueError):
                        compare_paged(*pair)

    def test_reject_shared_wrong_order_and_inflated_rss_limit(self):
        pair = [sample(0), sample(32)]
        for report in pair:
            report["complete_streams"][0]["case"] = "swapped"
        with self.assertRaisesRegex(ValueError, "order"):
            compare_paged(*pair)
        altered = sample(16)
        for row in altered["samples"][-3:]:
            row["memory"]["VmRSS"] = 65536
        altered.update(final_rss_kib=65536, maximum_final_rss_kib=70000)
        with self.assertRaisesRegex(ValueError, "RSS"):
            compare_paged(sample(0), altered)

    def test_invalid_round_stream_or_order_fails(self):
        for bad in ("short", "nan", "reordered", "incomplete"):
            report = sample(16)
            if bad == "short":
                report["rounds"] = 9
            if bad == "nan":
                report["complete_streams"][0]["tpot_ms"] = float("nan")
            if bad == "reordered":
                report["complete_streams"].reverse()
            if bad == "incomplete":
                report["samples"].pop()
            with self.assertRaises(ValueError):
                compare_paged(sample(0), report)


class NumaServiceTests(unittest.TestCase):
    def test_distinct_nodes_with_cpu_allow_list(self):
        import tempfile
        from pathlib import Path
        from numa_service import placements
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for node, cpu in [(0, 1), (0, 2), (1, 3), (2, 2)]:
                (root / f"node{node}/cpu{cpu}").mkdir(parents=True)
            (root / "has_memory").write_text("0-2,5")
            status = root / "status"
            status.write_text("Mems_allowed_list:\t0-2,5\n")
            self.assertEqual(placements([0, 1], root, {2, 3}, status), {0: {2}, 1: {3}})
            for plan in ([], [1], [0, 0], [0, 2], [0, 5], [0, -1]):
                with self.assertRaises(ValueError):
                    placements(plan, root, {2, 3}, status)
            with self.assertRaises(ValueError):
                placements([0, 1], root, {2}, status)
            (root / "has_memory").write_text("0,2")
            with self.assertRaisesRegex(ValueError, "no allowed local memory"):
                placements([0, 1], root, {2, 3}, status)
            (root / "has_memory").write_text("0-2")
            for spec in ("0,2", "1", "", "0-1,2-1", "0-1,", "0-1,x"):
                status.write_text("Mems_allowed_list: " + spec)
                with self.assertRaises(ValueError):
                    placements([0, 1], root, {2, 3}, status)
            status.write_text("Cpus_allowed_list: 0-3")
            with self.assertRaisesRegex(ValueError, "missing Mems_allowed_list"):
                placements([0, 1], root, {2, 3}, status)

    def test_distinct_service_and_client_cores_skip_smt(self):
        from pathlib import Path
        from numa_service import isolate_cores
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu, siblings in enumerate(["0,1", "0,1", "2", "3", "4,5", "4,5", "6", "7"]):
                path = root / f"cpu{cpu}/topology"
                path.mkdir(parents=True)
                (path / "thread_siblings_list").write_text(siblings)
            plan = {0: {0, 1, 2, 3}, 1: {5, 6, 7}}
            self.assertEqual(isolate_cores(plan, 2, root), ({0: {0, 2}, 1: {5, 6}}, {0: 3, 1: 7}))
            for threads in (0, -1, 3):
                with self.assertRaises(ValueError):
                    isolate_cores(plan, threads, root)
            with self.assertRaises(ValueError):
                isolate_cores({0: {0, 2}, 1: {1, 3}}, 1, root)

    def test_topology_replay_covers_driver_workers_and_an_unassigned_pmu_sibling(self):
        import json
        from pathlib import Path
        import tempfile
        from numa_service import cpu_topology, validate_topology

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu, siblings in enumerate(["0-1", "0-1", "2", "3"]):
                path = root / f"cpu{cpu}/topology"
                path.mkdir(parents=True)
                (path.parent / "node8").mkdir()
                (path / "thread_siblings_list").write_text(siblings)
                (path / "physical_package_id").write_text("4")
            mapping = cpu_topology(8, {0, 2}, 3, [({"cpu": 1}, 10)], root)
            with self.assertRaisesRegex(ValueError, "no longer belongs"):
                cpu_topology(7, {0, 2}, 3, root=root)
        assigned = {0, 2, 3}
        events = [(4, 1)]
        data = json.loads(json.dumps(mapping))
        self.assertEqual(validate_topology(data, 8, assigned, events), set(range(4)))
        for node, cpus, pmus in [(7, assigned, events), (8, assigned, [(7, 1)]),
                                  (8, assigned, None), (8, {0, 1, 2, 3}, events)]:
            with self.assertRaises(ValueError):
                validate_topology(data, node, cpus, pmus)
        for invalid in ([0], [1], [0, True], [0, 1, 1], [1, 0], []):
            data["1"]["siblings"] = invalid
            with self.assertRaises(ValueError):
                validate_topology(data, 8, assigned, events)

    def test_driver_affinity_restored_on_failure(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from numa_service import launch_isolated

        current = {1, 2, 3}
        def set_mask(pid, mask):
            self.assertEqual(pid, 0)
            nonlocal current
            current = mask

        @contextmanager
        def service():
            self.assertEqual(current, {1, 2})
            yield 42

        with patch('os.sched_getaffinity', create=True, side_effect=lambda _: current), \
             patch('os.sched_setaffinity', create=True, side_effect=set_mask):
            with self.assertRaisesRegex(RuntimeError, 'abort'):
                with launch_isolated(service(), {1, 2}, 3) as pid:
                    self.assertEqual((pid, current), (42, {3}))
                    raise RuntimeError('abort')
            self.assertEqual(current, {1, 2, 3})
            for mask, client in [({1}, 1), ({1}, 4), ({4}, 1), (set(), 1)]:
                with self.assertRaises(ValueError):
                    with launch_isolated(service(), mask, client):
                        self.fail('invalid placement admitted')

    def test_distinct_cores_require_a_feasible_worker_assignment(self):
        from numa_service import pool_assignment
        self.assertEqual(pool_assignment([], {}), {})
        # The first worker can move to CPU 3 to give the second worker CPU 2.
        masks = {11: [2, 3], 12: [2], 13: [3, 7]}
        self.assertEqual(pool_assignment(masks, masks), {11: 3, 12: 2, 13: 7})
        # Three CPUs in the union, but two workers can only run on CPU 2.
        with self.assertRaisesRegex(ValueError, "distinct service cores"):
            pool_assignment(masks, {11: [2], 12: [2], 13: [3, 7]})

    def test_snapshot_rejects_a_collapsed_pool_on_the_correct_node(self):
        from pathlib import Path
        from numa_service import snapshot
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid in (11, 12, 13):
                task = root / f"11/task/{tid}"
                task.mkdir(parents=True)
                (task / "status").write_text("Mems_allowed_list: 0\n")
                (task / "comm").write_text("server" if tid == 11 else "quantinfer-cpu-")
            (root / "11/numa_maps").write_text("0 default anon=4 N0=4 kernelpagesize_kB=4\n")
            masks = {11: {2, 3}, 12: {2}, 13: {2}}
            with self.assertRaisesRegex(ValueError, "distinct service cores"):
                snapshot(11, 0, {2, 3}, root, masks.get, workers=2)
            masks[13] = {2, 3}
            loaded = snapshot(11, 0, {2, 3}, root, masks.get, workers=2)
            self.assertEqual(loaded["possible_cpu_by_worker"], {12: 2, 13: 3})

    def test_thread_masks_and_mixed_page_sizes(self):
        from pathlib import Path
        from numa_service import snapshot, resident_kib
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid in [11, 12]:
                (root / f"11/task/{tid}").mkdir(parents=True)
                (root / f"11/task/{tid}/status").write_text("Mems_allowed_list: 0-2,5\n")
            (root / "11/numa_maps").write_text(
                "0 default anon=4 N0=2 N1=2 kernelpagesize_kB=4\n1 default file=/model N0=1 kernelpagesize_kB=2048\n")
            masks = {11: {2}, 12: {2, 3}}
            (root / "11/task/11/comm").write_text("server")
            (root / "11/task/12/comm").write_text("quantinfer-cpu-")
            result = snapshot(11, 0, {2, 3}, root, masks.get, workers=1)
            self.assertEqual(result["cpu_pool_tids"], [12])
            for wrong in (0, 2):
                with self.assertRaises(ValueError):
                    snapshot(11, 0, {2, 3}, root, masks.get, workers=wrong)
            self.assertEqual(result["mapped_kib_by_node"], {0: 2056, 1: 8})
            self.assertAlmostEqual(result["local_mapped_fraction"], 2056 / 2064)
            self.assertEqual(result["thread_mems_allowed"], {11: [0, 1, 2, 5], 12: [0, 1, 2, 5]})
            self.assertEqual(result["anonymous_kib_by_node"], {0: 8, 1: 8})
            self.assertEqual(result["local_anonymous_fraction"], 0.5)
            for node, allowed in [(2, {2, 3}), (0, {2})]:
                with self.assertRaises(ValueError):
                    snapshot(11, node, allowed, root, masks.get)
            def vanished(tid):
                if tid == 12:
                    raise ProcessLookupError
                return masks[tid]
            with self.assertRaises(ValueError):
                snapshot(11, 0, {2, 3}, root, vanished)
            (root / "11/task/12/status").write_text("Mems_allowed_list: 1-2")
            with self.assertRaisesRegex(ValueError, "thread 12 cannot allocate"):
                snapshot(11, 0, {2, 3}, root, masks.get)
            (root / "11/task/12/status").write_text("Mems_allowed_list: 0-1")
            (root / "11/numa_maps").write_text(
                "0 default file=/model anon=2 N0=2 kernelpagesize_kB=4\n"
                "1 default anon=1 N0=1 N1=2 kernelpagesize_kB=4\n"
                "2 default anon=42 N1=42 kernelpagesize_kB=4\n")
            with self.assertRaisesRegex(ValueError, "no resident anonymous"):
                snapshot(11, 0, {2, 3}, root, masks.get)
            self.assertEqual(snapshot(11, 1, {2, 3}, root, masks.get)["anonymous_kib_by_node"], {1: 168})
        for invalid in ["", "0 N0=42", "1 N1=-1 kernelpagesize_kB=4"]:
            with self.assertRaises(ValueError):
                resident_kib(invalid)

    def test_concurrent_replicas_count_the_full_wall_interval(self):
        import tempfile
        from pathlib import Path
        from numa_service import run_replicas
        def run(root, placement):
            node, cpus, barrier = placement
            self.assertEqual(root.name, f"node-{node}")
            self.assertEqual(cpus, {node})
            barrier.wait(timeout=3)
            return dict(numa=dict(start_monotonic=node, end_monotonic=node + 10), rounds=10, seconds=10,
                        requests=40, disconnects=10, concurrency=4)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_replicas({0: {0}, 1: {1}}, Path(tmp), run)
            self.assertEqual(result["overlap_seconds"], 9)
            self.assertAlmostEqual(result["aggregate_delivered_tokens_per_second"], 500 / 11)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_replicas({0: {0}, 11: {11}}, Path(tmp), run)


class NumaScalingTests(unittest.TestCase):
    @staticmethod
    def placement(node, cpus, tids):
        def snapshot():
            ids = [41, 42, *tids]
            return dict(pid=41, thread_affinity={t: sorted(cpus) for t in ids},
                        thread_mems_allowed={t: [node] for t in ids},
                        mapped_kib_by_node={node: 12, node + 1: 4}, local_mapped_fraction=.75,
                        anonymous_kib_by_node={node: 8}, local_anonymous_fraction=1.)
        return dict(startup=snapshot(), loaded=dict(snapshot(), cpu_pool_tids=tids,
                                                     possible_cpu_by_worker=dict(zip(tids, cpus))))

    @staticmethod
    def sample(node, scale=1):
        report = sample(32, seconds=scale)
        for stream in report["complete_streams"]:
            stream.update(ttft_ms=scale * 5, tpot_ms=scale * 6, duration_ms=scale * 50)
        report["client_latency"] = client_latency(report["complete_streams"])
        report["numa"] = dict(node=node, allowed_cpus=[node], client_cpu=2 + node,
                              **NumaScalingTests.placement(node, [node], []),
                              service_threads=1, start_monotonic=0, end_monotonic=10 * scale)
        return report

    def test_worker_activity_uses_linux_stat_fields_and_stable_task_ids(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from numa_service import worker_ticks, worker_activity

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "42/task"
            for tid in [42, 45, 44, 43]:
                (task / str(tid)).mkdir(parents=True)

            def record(tid, user, system, start, name="quantinfer-cpu-"):
                fields = ["S"] + ["0"] * 10 + [str(user), str(system)] + ["0"] * 6 + [str(start)]
                (task / str(tid) / "stat").write_text(f"{tid} ({name}) " + " ".join(fields))

            record(42, 55, 11, 2, "server (leader)")
            record(44, 30, 2, 10)
            record(43, 12, 2, 7, "quantinfer-cpu-0 )")
            # 45 exited after the directory listing.
            before = worker_ticks(42, 2, root)
            self.assertEqual(before, [dict(tid=43, start_ticks=7, cpu_ticks=14),
                                      dict(tid=44, start_ticks=10, cpu_ticks=32)])
            record(43, 60, 4, 7)
            with self.assertRaisesRegex(ValueError, "inactive"):
                worker_activity(before, worker_ticks(42, 2, root), [43, 44], 3, 100)
            record(44, 120, 12, 10)
            after = worker_ticks(42, 2, root)
            stats = worker_activity(before, after, [43, 44], 3, 100)
            self.assertEqual(stats["seconds_by_tid"], [dict(tid=43, seconds=.5), dict(tid=44, seconds=1.)])
            self.assertEqual(stats["seconds_per_delivered_token"], 1.5 / 50)
            for tids, rounds, hz in [([44, 45], 3, 100), ([43, 44], 1, 100), ([43, 44], 3, 0)]:
                with self.assertRaises(ValueError):
                    worker_activity(before, after, tids, rounds, hz)
            record(44, 120, 12, 11)
            with self.assertRaisesRegex(ValueError, "replaced"):
                worker_activity(before, worker_ticks(42, 2, root), [43, 44], 3, 100)
            with self.assertRaises(ValueError):
                worker_ticks(42, 3, root)
            record(44, -1, 0, 0)
            with self.assertRaises(ValueError):
                worker_ticks(42, 2, root)

    def test_worker_scheduler_samples_use_enclosing_window_and_observed_cpus(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from numa_service import worker_activity, worker_ticks

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid, cpu in [(43, 5), (44, 7)]:
                path = root / "42/task" / str(tid)
                path.mkdir(parents=True)
                fields = ["S"] + ["0"] * 36
                fields[11], fields[19], fields[36] = "22", "3", str(cpu)
                (path / "stat").write_text(f"{tid} (quantinfer-cpu-) " + " ".join(fields))
                (path / "schedstat").write_text("900000000 600 2")
            with patch("numa_service.time.monotonic_ns", side_effect=[3, 4, 5, 6]):
                before = worker_ticks(42, 2, root, sample_scheduler=True)
            self.assertEqual([v["last_cpu"] for v in before], [5, 7])
            after = [dict(v, read_begin_ns=999999990, read_end_ns=1000000003, cpu_ticks=97,
                          runtime_ns=1650000000) for v in before]
            def measure(a, b):
                return worker_activity(a, b, [43, 44], 3, 100, cpus=[5, 7])["scheduling"]
            self.assertEqual(measure(before, after), dict(window_ns=10**9, runtime_ns=1500000000,
                                                          average_running_workers=1.5))
            for change in (dict(last_cpu=6), dict(last_cpu=True), dict(read_begin_ns=1),
                           dict(read_end_ns=1), dict(runtime_ns=900000000), dict(runtime_ns=None),
                           dict(runtime_ns=2000000000)):
                with self.assertRaises(ValueError):
                    measure(before, [dict(after[0], **change), after[1]])
            for missing in (None, 0):
                self.assertIsNone(measure([dict(v, runtime_ns=missing) for v in before],
                                          [dict(v, runtime_ns=missing) for v in after])["average_running_workers"])
            (path / "schedstat").write_text("123")
            with self.assertRaisesRegex(ValueError, "schedstat"):
                worker_ticks(42, 2, root, sample_scheduler=True)

    def test_scaling_recomputes_multithread_cpu_cost_from_each_phase(self):
        import json
        from numa_service import scaling_ratios, worker_activity
        solo = {node: self.sample(node) for node in (0, 1)}
        both = {node: self.sample(node) for node in (0, 1)}
        for runs, scale in [(solo, 1), (both, 2)]:
            for node, row in runs.items():
                tids = [100 * scale + node * 2 + i for i in (0, 1)]
                cpus = [node, node + 4]
                before = [dict(tid=t, start_ticks=5, cpu_ticks=10, last_cpu=c, runtime_ns=1,
                               read_begin_ns=1, read_end_ns=2) for t, c in zip(tids, cpus)]
                after = [dict(v, cpu_ticks=10 + 30 * scale, runtime_ns=1 + 300000000 * scale,
                              read_begin_ns=10**9, read_end_ns=10**9 + 1) for v in before]
                activity = worker_activity(before, after, tids, row["rounds"], 100, cpus=cpus)
                row["numa"].update(service_threads=2, allowed_cpus=[node, node + 4],
                                   **self.placement(node, cpus, tids), worker_activity=activity)
        concurrent = dict(replicas=both, overlap_seconds=10, aggregate_delivered_tokens_per_second=50)
        result = scaling_ratios(solo, concurrent)
        self.assertEqual(result["per_node"][1]["worker_cpu_seconds_per_token"], 2.)
        self.assertEqual(result["per_node"][1]["average_running_workers"], 2.)
        for key in ("seconds_per_delivered_token", "seconds_by_tid", "scheduling"):
            stale = json.loads(json.dumps(both[0]["numa"]))
            stale["worker_activity"][key] = 0
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                scaling_ratios(solo, dict(concurrent, replicas={**both, 0: dict(both[0], numa=stale)}))
        from numa_service import median_ratios, pair_metrics, verify_scaling
        sample = dict(order=["isolated", "concurrent"], isolated=solo, concurrent=concurrent,
                      **pair_metrics(solo, concurrent))
        for node, row in solo.items():
            row["numa"].update(start_monotonic=10 * node, end_monotonic=10 * node + 10)
        for row in both.values():
            row["numa"].update(start_monotonic=20, end_monotonic=30)
        report = dict(samples=[sample], median_ratios=median_ratios([sample]))
        verify_scaling(json.loads(json.dumps(report)), 1)
        stale = json.loads(json.dumps(report))
        stats = stale["samples"][0]["isolated"]["1"]["numa"]["worker_activity"]
        stats["after_last_round"][0]["runtime_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            verify_scaling(stale, 1)
        # Retain older tick-only evidence, without mixing it with new measurements.
        for runs in [both, solo]:
            for row in runs.values():
                activity = row["numa"]["worker_activity"]
                del activity["scheduling"]
                for v in activity["after_first_round"] + activity["after_last_round"]:
                    for key in ["last_cpu", "runtime_ns", "read_begin_ns", "read_end_ns"]:
                        del v[key]
            if runs is both:
                with self.assertRaisesRegex(ValueError, "scheduler coverage"):
                    scaling_ratios(solo, concurrent)
        legacy = scaling_ratios(solo, concurrent)
        self.assertNotIn("average_running_workers", legacy["per_node"][1])
        self.assertEqual(legacy["per_node"][1]["worker_cpu_seconds_per_token"], 2.)
        del both[0]["numa"]["worker_activity"]
        with self.assertRaisesRegex(ValueError, "missing"):
            scaling_ratios(solo, concurrent)

    def test_tail_latency_uses_matching_streams_and_checks_complete_inputs(self):
        from numa_service import paired_latency
        first, second = self.sample(0), self.sample(0, 2)
        second["rounds"] += 1
        extra = dict(case="2", ttft_ms=1000, tpot_ms=2000, duration_ms=3000)
        second["complete_streams"].extend([extra, extra])
        self.assertEqual(set(paired_latency(first, second).values()), {2})
        self.assertEqual(set(paired_latency(second, first).values()), {.5})
        extra["ttft_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid"):
            paired_latency(first, second)
        extra["ttft_ms"] = 1000
        second["complete_streams"][3]["case"] = "different"
        with self.assertRaisesRegex(ValueError, "cases"):
            paired_latency(first, second)
        second["complete_streams"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            paired_latency(first, second)

    def test_compare_only_matching_socket_bandwidth_counters(self):
        from numa_service import scaling_ratios
        solo = {node: self.sample(node) for node in (0, 1)}
        replicas = {node: self.sample(node) for node in (0, 1)}
        concurrent = dict(replicas=replicas, overlap_seconds=10,
                          aggregate_delivered_tokens_per_second=50)
        for run, scale in [(solo, 1), (replicas, 2)]:
            for node, row in run.items():
                row["numa"]["imc"] = dict(
                    scope="physical socket, all processes", bytes_per_cas=64,
                    gb_per_second=dict(read=scale, write=3 / scale),
                    events=[dict(socket=node, cpu=node, pmu="uncore_imc_0", type=20, config=i + 1,
                                 direction=direction, enabled_ns=10_000_000_000,
                                 running_ns=10_000_000_000,
                                 cas=156_250_000 * scale if i == 0 else 468_750_000 // scale)
                            for i, direction in enumerate(("read", "write"))])
        record = replicas[1]["numa"]["imc"]
        record["events"].reverse()
        rates = scaling_ratios(solo, concurrent)["per_node"][1]
        self.assertEqual(rates["imc_read_gb_per_second"], 2)
        self.assertEqual(rates["imc_write_gb_per_second"], .5)
        record["scope"] = "process"
        with self.assertRaisesRegex(ValueError, "invalid NUMA bandwidth"):
            scaling_ratios(solo, concurrent)
        record["scope"] = "physical socket, all processes"
        # A mismatched pair of complete inventories would otherwise pass
        # replay if both phases omitted the same channel on one socket.
        for run in (solo, replicas):
            for event in run[1]["numa"]["imc"]["events"]:
                event["pmu"] = "uncore_imc_1"
        with self.assertRaisesRegex(ValueError, "inventory across replicas"):
            scaling_ratios(solo, concurrent)
        for run in (solo, replicas):
            for event in run[1]["numa"]["imc"]["events"]:
                event["pmu"] = "uncore_imc_0"
        record["gb_per_second"]["read"] *= 2
        with self.assertRaisesRegex(ValueError, "counter deltas"):
            scaling_ratios(solo, concurrent)
        record["gb_per_second"]["read"] /= 2
        for run in (solo, replicas):
            for event in run[1]["numa"]["imc"]["events"]:
                event["socket"] = 0
        with self.assertRaisesRegex(ValueError, "distinct sockets"):
            scaling_ratios(solo, concurrent)
        for run in (solo, replicas):
            for event in run[1]["numa"]["imc"]["events"]:
                event["socket"] = 1
        record["events"][0]["config"] += 1
        with self.assertRaisesRegex(ValueError, "IMC events"):
            scaling_ratios(solo, concurrent)
        del replicas[1]["numa"]["imc"]
        with self.assertRaisesRegex(ValueError, "IMC events"):
            scaling_ratios(solo, concurrent)

    def test_same_node_pairing_alternates_phases_and_keeps_raw_samples(self):
        import tempfile
        from pathlib import Path
        from numa_service import run_scaling

        def run(root, placement):
            node, cpus, barrier = placement
            self.assertEqual(cpus, {node})
            isolated = root.parent.name == "isolated"
            self.assertEqual(barrier.parties, 1 if isolated else 2)
            barrier.wait(timeout=3)
            return self.sample(node, 1 if isolated else 2 + node)

        with tempfile.TemporaryDirectory() as tmp:
            result = run_scaling({0: {0}, 1: {1}}, Path(tmp), run, 2)
        first, second = result["samples"]
        self.assertEqual(first["order"], ["isolated", "concurrent"])
        self.assertEqual(second["order"], ["concurrent", "isolated"])
        self.assertEqual(len(first["isolated"]), 2)
        self.assertEqual(first["paired_streams"], {0: 20, 1: 20})
        self.assertEqual(second["concurrent"]["overlap_seconds"], 20)
        summary = result["median_ratios"]
        self.assertAlmostEqual(summary["aggregate_efficiency"], 1 / 3)
        self.assertAlmostEqual(summary["overlap_fraction"], 2 / 3)
        self.assertEqual(summary["per_node"][0]["delivered_tokens_per_second"], .5)
        self.assertEqual(summary["per_node"][0]["ttft_ms_p95"], 2)
        self.assertEqual(summary["per_node"][1]["tpot_ms_p99"], 3)

    def test_scaling_rejects_batching_or_paging_only_after_paired_streams(self):
        from numa_service import pair_metrics, replica_window, verify_scaling
        solo = {node: self.sample(node) for node in (0, 1)}
        both = {node: self.sample(node) for node in (0, 1)}
        for node, report in solo.items():
            report["numa"].update(start_monotonic=10 * node, end_monotonic=10 * (node + 1))
        both[0].update(sample(32, rounds=11))
        for report in both.values():
            report["numa"].update(start_monotonic=20, end_monotonic=20 + report["seconds"])
        concurrent = dict(replicas=both, **replica_window(both))
        pair = dict(order=["isolated", "concurrent"], isolated=solo, concurrent=concurrent,
                    **pair_metrics(solo, concurrent))
        run = dict(samples=[pair], median_ratios=pair["ratios"])
        verify_scaling(run, 1)
        for missing in ("batched", "paged"):
            both[0].update(sample(32, rounds=11))
            rows = both[0]["samples"]
            for row in rows[:-1]:
                if missing == "batched":
                    row["metrics"].update(quantinfer_batched_forward_steps_total=0,
                                          quantinfer_batched_sequences_total=0)
                else:
                    row["metrics"]["quantinfer_paged_gqa_rows_total"] = 0
            if missing == "batched":
                rows[-1]["metrics"].update(quantinfer_batched_forward_steps_total=8,
                                           quantinfer_batched_sequences_total=26)
            with self.assertRaisesRegex(ValueError, missing):
                verify_scaling(run, 1)

    def test_scaling_replays_all_pairs_after_json_round_trip(self):
        import json
        import tempfile
        from pathlib import Path
        from numa_service import run_scaling, verify_scaling

        def run(root, placement):
            node, _, barrier = placement
            barrier.wait(timeout=3)
            return self.sample(node, 1 if root.parent.name == "isolated" else 2)

        with tempfile.TemporaryDirectory() as tmp:
            result = run_scaling({0: {0}, 1: {1}}, Path(tmp), run, 3)
        # Shift absolute times only. Node 1 runs first in each isolated phase.
        start = 0
        for pair in result["samples"]:
            for phase in pair["order"]:
                if phase == "isolated":
                    for node in (1, 0):
                        pair[phase][node]["numa"].update(start_monotonic=start, end_monotonic=start + 10)
                        start += 10
                else:
                    for row in pair[phase]["replicas"].values():
                        row["numa"].update(start_monotonic=start, end_monotonic=start + 20)
                    start += 20
        raw = json.dumps(result, allow_nan=False)
        verify_scaling(json.loads(raw), 3, duration_seconds=10, minimum_rounds=10,
                       nodes=[1, 0], threads=1, kv_page_tokens=32)
        for args in (dict(nodes=[0, 2]), dict(nodes=[0, 1, 1]), dict(threads=2),
                     dict(threads=True), dict(kv_page_tokens=0), dict(kv_page_tokens=16)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                verify_scaling(json.loads(raw), 3, **args)
        # All phases for node 1 agree and the paired metrics are unchanged.
        # The collector still cannot produce two different page sizes.
        mixed = json.loads(raw)
        for pair in mixed["samples"]:
            for phase in (pair["isolated"], pair["concurrent"]["replicas"]):
                phase["1"]["kv_page_tokens"] = 16
        with self.assertRaisesRegex(ValueError, "service settings"):
            verify_scaling(mixed, 3)
        # Every concurrent window is long enough. Each isolated replica
        # must still satisfy the same target even when all ratios replay.
        with self.assertRaisesRegex(ValueError, "requested duration"):
            verify_scaling(json.loads(raw), 3, duration_seconds=11)
        with self.assertRaisesRegex(ValueError, "incomplete service soak"):
            verify_scaling(json.loads(raw), 3, minimum_rounds=11)
        with self.assertRaisesRegex(ValueError, "CPU topology"):
            verify_scaling(json.loads(raw), 3, require_topology=True)
        with_topology = json.loads(raw)
        for pair in with_topology["samples"]:
            for phase in (pair["isolated"], pair["concurrent"]["replicas"]):
                for row in phase.values():
                    placement = row["numa"]
                    node = placement["node"]
                    placement["cpu_topology"] = {
                        str(cpu): dict(node=node, socket=node, siblings=[cpu, cpu + 4])
                        for cpu in (node, node + 2)}
        verify_scaling(with_topology, 3, require_topology=True)
        for change in ("missing", "shared", "moved"):
            bad = json.loads(json.dumps(with_topology))
            placement = bad["samples"][2]["concurrent"]["replicas"]["1"]["numa"]
            if change == "missing":
                del placement["cpu_topology"]
            elif change == "shared":
                placement["cpu_topology"]["3"]["siblings"] = [3, 4]
            else:
                placement["cpu_topology"]["3"]["siblings"] = [3, 8]
            with self.assertRaises(ValueError):
                verify_scaling(bad, 3)
        # These changes leave every paired throughput and latency ratio
        # intact. Both phases must still pass the original service gates.
        for phase in ("isolated", "concurrent"):
            for index, mutate in enumerate((
                lambda r: r["samples"].pop(),
                lambda r: r["samples"][-1]["metrics"].update(quantinfer_online_gqa_rows_total=7),
                lambda r: r.update(final_rss_kib=456),
                lambda r: r["samples"][3]["metrics"].update(quantinfer_batched_sequences_total=70),
                lambda r: r["samples"][0]["metrics"].pop("quantinfer_generated_tokens_total"),
                lambda r: r["samples"][-1]["metrics"].update(quantinfer_requests_rejected_total=9),
                lambda r: r["complete_streams"][-1].update(duration_ms=1.),
                lambda r: r["samples"][-1].update(elapsed_seconds=60),
                lambda r: r.update(all_reservations_drained=False),
                lambda r: r["client_latency"]["ttft_ms"].update(p99=7),
            )):
                with self.subTest(phase=phase, mutation=index), self.assertRaises(ValueError):
                    bad = json.loads(raw)
                    rows = bad["samples"][2][phase]
                    mutate(rows.get("replicas", rows)["1"])
                    verify_scaling(bad, 3)
        # Preserve every duration and ratio, but violate timing isolation
        # within a phase, between phases or across two adjacent pairs.
        for pair, node, start in [(0, "0", 9), (0, "0", 11), (2, "1", 79)]:
            bad = json.loads(raw)
            bad["samples"][pair]["isolated"][node]["numa"].update(
                start_monotonic=start, end_monotonic=start + 10)
            with self.assertRaisesRegex(ValueError, "phases overlap"):
                verify_scaling(bad, 3)
        for side in ("isolated", "concurrent"):
            bad = json.loads(raw)
            rows = bad["samples"][2][side]
            if side == "concurrent":
                rows = rows["replicas"]
            del rows["0"]["numa"]["startup"]
            with self.assertRaisesRegex(ValueError, "startup snapshot"):
                verify_scaling(bad, 3)
        with self.assertRaises(ValueError):
            verify_scaling(json.loads(raw), 2)
        with self.assertRaisesRegex(ValueError, "missing requested IMC"):
            verify_scaling(json.loads(raw), 3, require_imc=True)
        for change in ("order", "node", "placement", "seconds", "stream", "overlap", "throughput",
                       "paired", "ratio", "median"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evidence = json.loads(raw)
                sample = evidence["samples"][1]
                concurrent = sample["concurrent"]
                both = concurrent["replicas"]["1"]
                solo = sample["isolated"]["1"]
                if change == "order":
                    sample["order"].reverse()
                elif change == "node":
                    both["numa"]["node"] = solo["numa"]["node"] = 2
                elif change == "placement":
                    both["numa"]["client_cpu"] = solo["numa"]["client_cpu"] = 9
                elif change == "seconds":
                    solo["seconds"] += .5
                elif change == "stream":
                    both["complete_streams"][1]["tpot_ms"] *= 100
                elif change == "overlap":
                    concurrent["overlap_seconds"] += 1
                elif change == "throughput":
                    concurrent["aggregate_delivered_tokens_per_second"] += .1
                elif change == "paired":
                    sample["paired_streams"]["1"] -= 2
                elif change == "ratio":
                    sample["ratios"]["per_node"]["1"]["ttft_ms_p95"] += .1
                else:
                    evidence["median_ratios"]["aggregate_efficiency"] += .1
                verify_scaling(evidence, 3)

    def test_replay_checks_each_endpoint_mask_pool_and_resident_totals(self):
        import json
        from numa_service import verify_placement
        source = dict(node=1, allowed_cpus=[2, 6], service_threads=2,
                      **self.placement(1, [2, 6], [43, 44]))
        verify_placement(source)
        raw = json.dumps(source)
        verify_placement(json.loads(raw))
        old = json.loads(raw)
        for phase in ("startup", "loaded"):
            del old[phase]["pid"]
        verify_placement(old)
        for phase in ("startup", "loaded"):
            for edit in [
                lambda s: s.update(pid=42),
                lambda s: s["thread_affinity"].update({"41": [2, 3]}),
                lambda s: s["thread_affinity"].update({"41": []}),
                lambda s: s["thread_mems_allowed"].update({"42": [0]}),
                lambda s: s["thread_mems_allowed"].pop("41"),
                lambda s: s.update(local_mapped_fraction=1.),
                lambda s: s.update(local_anonymous_fraction=0.),
                lambda s: s.update(anonymous_kib_by_node={"1": 16}),
                lambda s: s["mapped_kib_by_node"].update({"1": 13}),
                lambda s: s["mapped_kib_by_node"].update({"2": -1}),
                lambda s: s["mapped_kib_by_node"].update({"01": 12}),
            ]:
                with self.subTest(phase=phase, edit=edit), self.assertRaises(ValueError):
                    changed = json.loads(raw)
                    edit(changed[phase])
                    verify_placement(changed)
        for edit in [
            lambda s: s["thread_affinity"].update({"44": [2]}),
            lambda s: s["possible_cpu_by_worker"].update({"43": 6}),
            lambda s: s.update(cpu_pool_tids=[43, 43]),
            lambda s: s.update(cpu_pool_tids=[43, 45]),
            lambda s: s.pop("possible_cpu_by_worker"),
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                changed = json.loads(raw)
                edit(changed["loaded"])
                verify_placement(changed)

    def test_scaling_rejects_reused_service_or_driver_cpus_even_in_matching_phases(self):
        from numa_service import scaling_ratios
        for change in (dict(client_cpu=1), dict(client_cpu=2), dict(allowed_cpus=[0]),
                       dict(service_threads=2), dict(allowed_cpus=[2])):
            solo = {node: self.sample(node) for node in (0, 1)}
            solo[1]["numa"].update(change)
            concurrent = dict(replicas=solo, overlap_seconds=10, aggregate_delivered_tokens_per_second=50)
            with self.assertRaisesRegex(ValueError, "separate service and driver CPUs"):
                scaling_ratios(solo, concurrent)

    def test_rejects_different_placement_workload_and_invalid_timing(self):
        from numa_service import scaling_ratios
        isolated = {node: self.sample(node) for node in (0, 1)}
        for key, value in [("client_cpu", 8), ("allowed_cpus", [5]), ("service_threads", 4),
                           ("kv_page_tokens", 16), ("concurrency", 3), ("seconds", 0),
                           ("requests", 39), ("disconnects", 9), ("seconds", float("nan"))]:
            replicas = {node: self.sample(node) for node in (0, 1)}
            row = replicas[1]
            (row if key in row else row["numa"])[key] = value
            with self.assertRaises(ValueError):
                scaling_ratios(isolated, dict(replicas=replicas, overlap_seconds=10,
                                              aggregate_delivered_tokens_per_second=50))


class ImcTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.sys = Path(directory.name)
        self.plan = {7: {1, 2}, 3: {4}}
        for cpu, socket in [(1, 12), (2, 12), (4, 0)]:
            path = self.sys / f"devices/system/cpu/cpu{cpu}/topology/physical_package_id"
            path.parent.mkdir(parents=True)
            path.write_text(str(socket))
        for channel in (0, 1):
            self.pmu = self.sys / f"bus/event_source/devices/uncore_imc_{channel}"
            (self.pmu / "events").mkdir(parents=True)
            (self.pmu / "format").mkdir()
            (self.pmu / "type").write_text(str(20 + channel))
            (self.pmu / "cpumask").write_text("1,4\n")
            (self.pmu / "format/event").write_text("config:0-7")
            (self.pmu / "format/umask").write_text("config:8-15,32-55")
            for direction, mask in [("read", "0x103"), ("write", "0x0c")]:
                event = self.pmu / f"events/cas_count_{direction}"
                event.write_text(f"event=0x04,umask={mask}\n")
                event.with_suffix(".unit").write_text("MiB\n")
                event.with_suffix(".scale").write_text("6.103515625e-5\n")

    def test_package_coverage_and_counter_delta(self):
        from numa_imc import discover, bandwidth
        events = discover(self.plan, self.sys)
        self.assertEqual([e["config"] for e in events[7]], [0x100000304, 0xc04] * 2)
        self.assertEqual([e["socket"] for e in events[7]], [12] * 4)
        self.assertEqual([e["cpu"] for e in events[3]], [4] * 4)
        first = [(e, (77, 8000, 6000)) for e in events[7]]
        last = [(e, (77 + 1000000 * (i + 1), 2000008000, 2000006000))
                for i, e in enumerate(events[7])]
        result = bandwidth(first, last, 2)
        self.assertEqual(result["gb_per_second"], {"read": .128, "write": .192})
        self.assertEqual(result["events"][0]["cas"], 1000000)
        for seconds in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                bandwidth(first, last, seconds)
        for invalid in (last[:-1], last[::-1], [(last[0][0], (1, 4, 4)), *last[1:]],
                        [(last[0][0], (88, 2000008000, 1000006000)), *last[1:]]):
            with self.assertRaises(ValueError):
                bandwidth(first, invalid, 2)

    def test_imc_representative_can_be_outside_the_worker_subset(self):
        from unittest.mock import patch
        from numa_imc import discover
        from numa_service import isolate_cores
        # CPU 1 represents the socket, while CPU 0 runs its service.
        plan = {7: {0, 1, 2}, 3: {4, 5}}
        root = self.sys / "devices/system/cpu"
        for node, cpus in plan.items():
            for cpu in cpus:
                topo = root / f"cpu{cpu}/topology"
                topo.mkdir(parents=True, exist_ok=True)
                (topo / "physical_package_id").write_text("12" if node == 7 else "0")
                (topo / "thread_siblings_list").write_text(str(cpu))
        with (patch("numa_service.placements", return_value=plan),
              patch("numa_service.isolate_cores", side_effect=lambda p, t: isolate_cores(p, t, root)),
              patch("numa_imc.discover", side_effect=lambda p: discover(p, self.sys))):
            services, clients, events = replica_plan([7, 3], 1, True)
            self.assertEqual(services, {7: {0}, 3: {4}})
            self.assertEqual(clients, {7: 1, 3: 5})
            self.assertEqual({event["cpu"] for event in events[7]}, {1})
            self.assertEqual(replica_plan([7, 3], None, False), (plan, {}, {}))

    def test_refuse_shared_socket_unavailable_cpu_and_ambiguous_units(self):
        from numa_imc import discover
        for plan in ({0: {1}, 1: {2}}, {0: {2}, 1: {4}}, {0: {1, 4}}):
            with self.assertRaises(ValueError):
                discover(plan, self.sys)
        (self.pmu / "format/umask").write_text("config:4-11")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            discover(self.plan, self.sys)
        (self.pmu / "format/umask").write_text("config:8-15,32-55")
        (self.pmu / "events/cas_count_read.unit").write_text("MB")
        with self.assertRaisesRegex(ValueError, "64-byte"):
            discover(self.plan, self.sys)
        with self.assertRaisesRegex(ValueError, "no Intel"):
            discover(self.plan, self.sys / "missing")

    def test_imc_discovery_rejects_aliases_before_opening_counters(self):
        from numa_imc import discover
        (self.pmu / "type").write_text("20")
        with self.assertRaisesRegex(ValueError, "share a PMU type"):
            discover(self.plan, self.sys)
        (self.pmu / "type").write_text("21")
        read = (self.pmu / "events/cas_count_read").read_text()
        (self.pmu / "events/cas_count_write").write_text(read)
        with self.assertRaisesRegex(ValueError, "identical IMC"):
            discover(self.plan, self.sys)

    def test_imc_replay_rejects_aliased_or_invalid_counter_identities(self):
        from numa_imc import discover, event_rates
        events = [dict(e, enabled_ns=10**9, running_ns=10**9, cas=10**6)
                  for e in discover(self.plan, self.sys)[7]]
        aliases = [dict(event, pmu="uncore_imc_2") for event in events[:2]]
        with self.assertRaisesRegex(ValueError, "share a PMU type"):
            event_rates(events + aliases, 1)
        for change in (dict(cpu=True), dict(socket=-1), dict(type=2**32), dict(config=2**64),
                       dict(config=0), dict(config=events[1]["config"]), dict(pmu=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                event_rates([dict(events[0], **change), *events[1:]], 1)
        with self.assertRaises(ValueError):
            event_rates(events, True)

    def test_imc_replay_rejects_partial_duplicate_and_multiplexed_channels(self):
        from numa_imc import discover, event_rates
        events = [dict(e, enabled_ns=10**9, running_ns=10**9, cas=10**6)
                  for e in discover(self.plan, self.sys)[7]]
        self.assertEqual(event_rates(events, 1), dict(read=.128, write=.128))
        for bad in (events[:-1], [*events, events[0]],
                    [dict(events[0], running_ns=999_999_999), *events[1:]],
                    [dict(events[0], socket=0), *events[1:]],
                    [dict(events[0], cpu=8), *events[1:]],
                    [dict(events[0], cas=-1), *events[1:]]):
            with self.assertRaises(ValueError):
                event_rates(bad, 1)

    def test_counter_abi_and_error_cleanup(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        import ctypes
        import numa_imc
        import struct
        events = numa_imc.discover(self.plan, self.sys)[7]
        with patch.object(numa_imc.platform, "system", return_value="Linux"), \
             patch.object(numa_imc.platform, "machine", return_value="x86_64"), \
             patch.object(numa_imc.ctypes, "CDLL") as loader, \
             patch.object(numa_imc.os, "close") as close:
            syscall = loader.return_value.syscall
            syscall.side_effect = [41, -1]
            with self.assertRaises(OSError), ExitStack() as stack:
                numa_imc.open_counters(events, stack)
            close.assert_called_once_with(41)
            number, attr, pid, cpu, group, flags = syscall.call_args_list[0].args
            self.assertEqual((number, pid, cpu, group, flags), (298, -1, 1, -1, 8))
            self.assertEqual(struct.unpack("=IIQQQQ24x", ctypes.string_at(attr, 64)),
                             (20, 64, 0x100000304, 0, 0, 3))
        with patch.object(numa_imc.os, "read", return_value=struct.pack("=QQQ", 5, 6, 7)):
            self.assertEqual(numa_imc.snapshot([(events[0], 41)]), [(events[0], (5, 6, 7))])


if __name__ == "__main__":
    unittest.main()
