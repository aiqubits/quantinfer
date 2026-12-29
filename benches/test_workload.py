"""Workload gates reject noisy, incomplete, changed and regressed measurements."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from workload import (MEMORY, TIMINGS, compare, digest, generated_tokens, gqa_dispatch, host_glibc,
                      inventory, sample_pair, steal_fraction, validate_sample)


def row():
    metrics = {key: 100 for key in (*TIMINGS, *MEMORY, "kv_cache_bytes", "kv_cache_capacity_bytes")}
    metrics["cpu_execution"] = {"requested_isa": "Avx2", "effective_isa": "Avx2",
                                "effective_threads": 1, "requested_threads": 1,
                                "matmul_dispatch": [{"isa": "Avx2", "layout": "row_major"}]}
    return {"metrics": metrics, "tokens": list(range(8))}


def pairs():
    return {kind: [row() for _ in range(3)] for kind in ("reference", "current")}


class WorkloadTests(unittest.TestCase):
    def test_short_f32_chunks_borrow_score_rows_only_through_2048(self):
        for isa in ('Avx2', 'Avx512'):
            for length, tiled in [(8, 0), (15, 0), (16, 16), (136, 128), (264, 260),
                                  (269, 264), (520, 516), (1032, 1024), (2040, 2040),
                                  (2056, 2056)]:
                with self.subTest(isa=isa, length=length):
                    for strict in (False, True):
                        result = gqa_dispatch(isa, length, 128, 8, 2, kv_only=strict)
                        total = sum(result.get(k, {}).get('query_rows', 0)
                                    for k in ('gqa_prefill', 'gqa_prefill_wide'))
                        self.assertEqual(total, tiled * (27 if strict else 28))
                        self.assertEqual(result['gqa_decode']['calls'], 8 * 28)
            for storage in ('f16', 'q8_0'):
                result = gqa_dispatch(isa, 264, 128, 1, 1, storage=storage)
                self.assertEqual(result['gqa_prefill']['query_rows'], (264 if isa == 'Avx2' else 8) * 28)
            online = gqa_dispatch(isa, 264, 128, 1, 1, online=True)
            self.assertEqual(online['gqa_online']['query_rows'], 264 * 28)

    def test_short_and_mixed_f32_tiles_cover_each_row_once(self):
        for length, chunk, wide, narrow in [
                (15, 128, 0, 0), (16, 128, 16, 0), (26, 128, 24, 0), (31, 128, 24, 4),
                (127, 128, 120, 4), (96, 32, 96, 0), (128, 32, 128, 0), (256, 64, 256, 0),
                (256, 120, 240, 16), (168, 128, 168, 0), (165, 128, 160, 4),
                (254, 128, 248, 4), (293, 128, 256, 36), (319, 128, 256, 60),
                (325, 128, 320, 4), (511, 128, 504, 4), (2047, 128, 2040, 4),
                (2175, 128, 2048, 124),
                (144, 128, 128, 16), (136, 136, 0, 136)]:
            for strict, layers in [(False, 28), (True, 27)]:
                with self.subTest(length=length, chunk=chunk, strict=strict):
                    result = gqa_dispatch('Avx512', length, chunk, 8, 2, kv_only=strict)
                    self.assertEqual(result.get('gqa_prefill_wide', {}).get('query_rows', 0), wide * layers)
                    self.assertEqual(result.get('gqa_prefill', {}).get('query_rows', 0), narrow * layers)

    def test_unaligned_continuation_leaves_compact_and_frozen_dispatch_unchanged(self):
        for options in (dict(storage='f16'), dict(storage='q8_0'), dict(pre_short_wide_reference=True)):
            result = gqa_dispatch('Avx512', 165, 128, 8, 1, **options)
            self.assertEqual(result['gqa_prefill_wide']['query_rows'], 128 * 28)
            self.assertEqual(result['gqa_prefill']['query_rows'], 36 * 28)

    def test_host_glibc_version_is_reported_only_if_available(self):
        with patch("workload.os.confstr", create=True, return_value="glibc 2.43") as confstr:
            self.assertEqual(host_glibc(), "glibc 2.43")
            confstr.assert_called_once_with("CS_GNU_LIBC_VERSION")
        for error in (ValueError, OSError, AttributeError):
            with patch("workload.os.confstr", create=True, side_effect=error):
                self.assertIsNone(host_glibc())

    def test_current_and_reference_must_select_the_same_isa_and_threads(self):
        for key, value in (("requested_isa", "Scalar"), ("effective_isa", "Scalar"),
                           ("requested_threads", 2), ("effective_threads", 2)):
            samples = pairs()
            for sample in samples["current"]:
                sample["metrics"]["cpu_execution"][key] = value
            result = compare(samples)
            self.assertEqual(result["status"], "failed", key)
            self.assertTrue(any("execution" in failure for failure in result["failures"]))

    def test_missing_or_invalid_isa_on_both_sides_cannot_count_as_equal(self):
        for value in (None, "unknown", 1):
            samples = pairs()
            for rows in samples.values():
                for sample in rows:
                    sample["metrics"]["cpu_execution"]["effective_isa"] = value
            self.assertEqual(compare(samples)["status"], "failed", value)

    def test_same_selected_isa_can_compare_changed_kernel_dispatch(self):
        samples = pairs()
        for sample in samples["current"]:
            sample["metrics"]["cpu_execution"]["matmul_dispatch"][0].update(
                isa="Scalar", kernel="new_output_row_kernel")
        self.assertEqual(compare(samples)["status"], "passed")

    def test_fixed_gates_and_all_raw_outliers_are_retained(self):
        self.assertEqual(compare(pairs())["status"], "passed")
        for key, value in (("prefill_ms", 136), ("model_load_ms", 136),
                           ("profile_decode_tokens_per_sec", 69), ("peak_rss_kib", 111),
                           ("workspace_allocated_bytes", 111), ("kv_cache_bytes", 101)):
            samples = pairs()
            for sample in samples["current"]:
                sample["metrics"][key] = value
            result = compare(samples)
            self.assertEqual(result["status"], "failed", key)
            self.assertTrue(any(key in failure for failure in result["failures"]))
        samples = pairs()
        samples["reference"][0]["metrics"]["prefill_ms"] = 126
        self.assertEqual(compare(samples)["status"], "failed")
        self.assertEqual(samples["reference"][0]["metrics"]["prefill_ms"], 126)

    def test_tokens_dispatch_and_logical_kv_identity(self):
        for key in ("cpu_execution", "kv_cache_capacity_bytes"):
            samples = pairs()
            samples["current"][0]["metrics"][key] = {} if key == "cpu_execution" else 101
            self.assertEqual(compare(samples)["status"], "failed")
        samples = pairs()
        samples["current"][2]["tokens"][-1] = 10
        self.assertEqual(compare(samples)["status"], "failed")
        with self.assertRaises(ValueError):
            compare({"current": [row()], "reference": [row()]})

    def test_finite_positive_measurements_and_fixed_work_are_required(self):
        case = {"tokens": [1, 2], "threads": 1}
        report = {"cli_sha256": "a", "artifact_sha256": "b", "artifact_digest_scope": "whole_file",
                  "metrics": {**row()["metrics"], "decode_tokens": 8,
                              "max_sequence_length": 18, "prefill_chunk_size": 2}}
        validate_sample(report, list(range(8)), case, "a", "b", "whole_file")
        for key, value in (("prefill_ms", float("nan")), ("peak_rss_kib", 0),
                           ("decode_tokens", 7), ("max_sequence_length", 64)):
            changed = copy.deepcopy(report)
            changed["metrics"][key] = value
            with self.assertRaises(ValueError):
                validate_sample(changed, list(range(8)), case, "a", "b", "whole_file")
        with self.assertRaises(ValueError):
            validate_sample(report, list(range(8)), case, "changed", "b", "whole_file")
        with self.assertRaises(ValueError):
            validate_sample(report, list(range(7)) + [151935], case, "a", "b", "whole_file")
        for key, value in (("requested_isa", "unknown"), ("effective_isa", None),
                           ("requested_threads", True), ("effective_threads", 0)):
            changed = copy.deepcopy(report)
            changed["metrics"]["cpu_execution"][key] = value
            with self.assertRaises(ValueError):
                validate_sample(changed, list(range(8)), case, "a", "b", "whole_file")

    def test_generated_tokens_cannot_be_missing_or_ambiguous(self):
        self.assertEqual(generated_tokens("generated_text=x=y\ngenerated_tokens=[1, 2]\n"), [1, 2])
        for text in ("", "generated_tokens=[NaN]", "generated_tokens=[1]\ngenerated_tokens=[2]"):
            with self.assertRaises(ValueError):
                generated_tokens(text)

    def test_package_inventory_includes_payload_not_only_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "qif.json").write_text("{}")
            (root / "weights").mkdir()
            payload = root / "weights/data"
            payload.write_bytes(b"first")
            original = inventory(root)
            payload.write_bytes(b"other")
            self.assertNotEqual(original, inventory(root))

    def test_cpu_steal_and_backwards_counter_rejection(self):
        before = {"cpu0": [0] * 8}
        self.assertEqual(steal_fraction(before, {"cpu0": [99, 0, 0, 0, 0, 0, 0, 1]}), .01)
        with self.assertRaises(ValueError):
            steal_fraction({"cpu0": [1] * 8}, before)

    def test_cpu_steal_requires_every_selected_cpu_to_advance(self):
        before = {"cpu0": [0]*8, "cpu2": [11]*8}
        after = {"cpu0": [99] + [0]*6 + [1], "cpu2": [211] + [11]*6 + [13]}
        self.assertEqual(steal_fraction(before, after, [0, 2]), 3 / 302)
        for cpus in ([0], [0, 0], [0, 1], [0, 2, 4]):
            with self.assertRaises(ValueError):
                steal_fraction(before, after, cpus)
        for bad in ({}, {"cpu0": [1]*8}, dict(after, cpu2=[11]*8), dict(after, cpu2=[12]*7),
                    dict(after, cpu2=[12]*7 + [True]), dict(after, cpu2=[12]*7 + [-1])):
            with self.assertRaises(ValueError):
                steal_fraction(before, bad)
        with self.assertRaises(ValueError):
            steal_fraction({}, {})

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux CPU affinity")
    def test_sampler_pins_children_and_keeps_warmups_plus_six_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cli = root / "cli"
            cli.write_text('''#!/usr/bin/env python3
import hashlib, json, os, pathlib, sys
def arg(name): return sys.argv[sys.argv.index(name) + 1]
def sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
metrics = ''' + repr(row()["metrics"]) + '''
metrics.update(decode_tokens=8, max_sequence_length=18, prefill_chunk_size=2)
pathlib.Path(arg("--profile-report")).write_text(json.dumps(dict(
    schema_version=1, metrics=metrics, artifact_sha256=sha(arg("--input")),
    artifact_digest_scope="whole_file", cli_sha256=sha(sys.argv[0]),
    observed_affinity=sorted(os.sched_getaffinity(0)))))
print("generated_tokens=[0, 1, 2, 3, 4, 5, 6, 7]")
''')
            cli.chmod(0o700)
            model = root / "model"
            model.write_bytes(b"fixture")
            cpus = [min(os.sched_getaffinity(0))]
            # The child affinity, process reports and files remain real. Drive the
            # external scheduling noise explicitly, including the rejection path.
            def sample(steal, isa=None):
                cpu = f"cpu{cpus[0]}"
                counters = [{cpu: [0] * 8}, {cpu: [100 - steal] + [0] * 6 + [steal]}]
                with patch("workload.cpu_counters", side_effect=counters):
                    return sample_pair(current=cli, reference=cli, model=model,
                                       case={"tokens": [1, 2], "threads": 1}, cpus=cpus,
                                       directory=root / (isa or ("samples" if steal == 1 else "noisy")),
                                       cpu_isa=isa)
            noisy = sample(2)
            self.assertEqual(noisy["status"], "failed")
            self.assertTrue(any("CPU steal fraction" in msg for msg in noisy["failures"]))
            result = sample(1)
            self.assertEqual(steal_fraction(result['cpu_before'], result['cpu_after'], cpus), .01)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["raw"]), 8)
            self.assertEqual(result["cli_sha256"]["current"], digest(cli))
            for raw in result["raw"]:
                path = root / "samples" / raw["report"]
                self.assertEqual(json.loads(path.read_text())["observed_affinity"], cpus)
                process = root / "samples" / raw["process_report"]
                self.assertEqual(digest(process), raw["process_sha256"])
                observed = json.loads(process.read_text())
                self.assertNotIn('--cpu-isa', observed['command'])
                self.assertEqual(observed['outcome'], 'success')
                self.assertEqual(observed['binding']['label'], raw['label'])
                self.assertEqual(observed['binding']['cli_sha256'], digest(cli))

            for isa in ('avx2', 'avx512'):
                result = sample(1, isa)
                self.assertEqual(len(result['raw']), 8)
                for raw in result['raw']:
                    process = root / isa / raw['process_report']
                    command = json.loads(process.read_text())['command']
                    self.assertEqual(command.count('--cpu-isa'), 1)
                    self.assertEqual(command[-2:], ['--cpu-isa', isa])
            with self.assertRaisesRegex(ValueError, 'paired CPU ISA'):
                sample(1, 'invalid')


if __name__ == "__main__":
    unittest.main()
