"""Regression checks for false-green acceptance coverage."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from qwen3_scope import CASES, VARIANTS, verify


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.commit = "a" * 40
        self.manifest = {"model_id": "Qwen/Qwen3-0.6B", "source_revision": "checkpoint"}
        base = {**self.manifest, "source_commit": self.commit, "passed": True}
        self.reports = {"native-qif-quality": {**base, "records": [
            {"variant": v, "profile": p, "codec": c, "tensor_count": 311}
            for v, p, c in itertools.product(VARIANTS, ("single", "package"), ("none", "zstd", "lz4"))
        ]}, "k-quant-quality": {**base, "model": "qwen3", "violations": [], "records": [
            {"variant": v, "qif_artifact_sha256": dict.fromkeys(("single/model.qif", "package/qif.json",
             "package/index.qifi", "package/metadata.qmb", "package/shard-00000.qifd"), "b" * 64)}
            for v in VARIANTS[3:]
        ]}, "sequence-quality": {**base, "cases": [
            {"case": c, "prompt_tokens": 2048 if c == "long_prefill" else 26,
             "positions": 2, "kv": [None] * 28} for c in sorted(CASES)
        ]}}
        for v in VARIANTS[:3]:
            self.reports[f"{v}-cpu-execution"] = {**base, "workloads": [
                {"isa": isa, "requested_threads": t, "effective_threads": t,
                 "case": c, "prompt_tokens": 256 if c == "long_prefill" else 26, "samples": [1]}
                for isa, t, c in itertools.product(("Scalar", "Avx2"), (1, 4), ("english", "long_prefill"))
            ]}

    def verify(self, scope="full"):
        for name, report in self.reports.items():
            (self.root / f"qwen3-{name}.json").write_text(json.dumps(report))
        return verify(self.root, scope, self.commit, self.manifest)

    def test_full_records_actual_cpu_limit(self):
        report = self.verify()
        self.assertEqual(report["native_qif_combinations"], 36)
        self.assertEqual(report["sequence_prompt_tokens"]["long_prefill"], 2048)
        self.assertEqual(report["cpu_execution"]["q4_0"]["long_prompt_tokens"], 256)
        self.assertEqual(len(report["report_sha256"]), 6)

    def test_smoke_cannot_be_used_as_full(self):
        self.reports["native-qif-quality"]["records"] = self.reports["native-qif-quality"]["records"][:18]
        self.short_sequence()
        self.assertEqual(self.verify("smoke")["native_qif_combinations"], 18)
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            self.verify()

    def short_sequence(self):
        next(r for r in self.reports["sequence-quality"]["cases"] if r["case"] == "long_prefill")["prompt_tokens"] = 256

    def test_duplicate_cannot_replace_missing_combination(self):
        rows = self.reports["native-qif-quality"]["records"]
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify()

    def test_old_commit_rejected(self):
        self.reports["sequence-quality"]["source_commit"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "source commit mismatch"):
            self.verify()

    def test_short_sequence_rejected_with_full_matrix(self):
        self.short_sequence()
        with self.assertRaisesRegex(ValueError, "required length"):
            self.verify()

    def test_gguf_only_k_quant_is_not_qif_parity(self):
        self.reports["k-quant-quality"]["records"][0].pop("qif_artifact_sha256")
        with self.assertRaises(KeyError):
            self.verify()

    def test_missing_cpu_thread_case_rejected(self):
        self.reports["q4_0-cpu-execution"]["workloads"].pop()
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            self.verify()

    def test_incomplete_test_rejected(self):
        self.reports["k-quant-quality"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "did not complete"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
