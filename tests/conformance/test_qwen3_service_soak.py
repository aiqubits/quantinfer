"""Offline checks for paired dense and paged service acceptance."""
import unittest

from qwen3_service_soak import compare_paged, page_options


def sample(page, rounds=10, seconds=1., latency=100.):
    return {
        "rounds": rounds, "kv_page_tokens": page,
        "samples": [{"elapsed_seconds": seconds,
                     "metrics": {"quantinfer_paged_gqa_rows_total": (i + 1) * 28 if page else 0,
                                 "quantinfer_online_gqa_rows_total": 0}}
                    for i in range(rounds)],
        "complete_streams": [{"case": str(i), "ttft_ms": latency, "tpot_ms": latency}
                             for i in range(2 * rounds)],
    }


class ServicePair(unittest.TestCase):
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
            self.assertFalse(compare_paged(sample(0), slow)["passed"])

    def test_missing_or_wrong_dispatch_fails(self):
        for a, b in [(0, 0), (16, 32)]:
            with self.assertRaises(ValueError):
                compare_paged(sample(a), sample(b))
        missing = sample(16)
        missing["samples"][-1]["metrics"]["quantinfer_paged_gqa_rows_total"] = 0
        with self.assertRaises(ValueError):
            compare_paged(sample(0), missing)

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
            self.assertEqual(placements([0, 1], root, {2, 3}), {0: {2}, 1: {3}})
            for plan in ([], [1], [0, 0], [0, 2], [0, 5], [0, -1]):
                with self.assertRaises(ValueError):
                    placements(plan, root, {2, 3})
            with self.assertRaises(ValueError):
                placements([0, 1], root, {2})

    def test_thread_masks_and_mixed_page_sizes(self):
        from pathlib import Path
        from numa_service import snapshot, resident_kib
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid in [11, 12]:
                (root / f"11/task/{tid}").mkdir(parents=True)
            (root / "11/numa_maps").write_text(
                "0 default N0=2 N1=2 kernelpagesize_kB=4\n1 default N0=1 kernelpagesize_kB=2048\n")
            masks = {11: {2}, 12: {2, 3}}
            result = snapshot(11, 0, {2, 3}, root, masks.get)
            self.assertEqual(result["mapped_kib_by_node"], {0: 2056, 1: 8})
            self.assertAlmostEqual(result["local_mapped_fraction"], 2056 / 2064)
            for node, allowed in [(2, {2, 3}), (0, {2})]:
                with self.assertRaises(ValueError):
                    snapshot(11, node, allowed, root, masks.get)
            def vanished(tid):
                if tid == 12:
                    raise ProcessLookupError
                return masks[tid]
            with self.assertRaises(ValueError):
                snapshot(11, 0, {2, 3}, root, vanished)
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
            return dict(numa=dict(start_monotonic=node, end_monotonic=node + 10), rounds=10)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_replicas({0: {0}, 1: {1}}, Path(tmp), run)
            self.assertEqual(result["overlap_seconds"], 9)
            self.assertAlmostEqual(result["aggregate_delivered_tokens_per_second"], 500 / 11)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_replicas({0: {0}, 11: {11}}, Path(tmp), run)


if __name__ == "__main__":
    unittest.main()
