"""Inventory rejection tests; these are not real-model acceptance executions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import acceptance_summary as summary


REPOSITORY = Path(__file__).resolve().parents[1]
CATALOG = REPOSITORY / "docs/architecture/evidence/qwen3-software-mvp-2026-12"


class AcceptanceSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name) / "catalog"
        shutil.copytree(CATALOG, self.base)
        self.manifest = self.base / "manifest.json"
        self.data = json.loads(self.manifest.read_text())

    def run_summary(self):
        self.manifest.write_text(json.dumps(self.data))
        # Schema tests isolate the review inventory. Source verification has
        # a real tracked-file rejection test and a separate pinned checkout in CI.
        with patch.object(summary, "verify_execution_source"):
            return summary.summarize(self.manifest, REPOSITORY)

    def edit_review(self, item, change):
        path = self.base / item["path"]
        review = json.loads(path.read_text())
        change(review)
        path.write_text(json.dumps(review))
        item["sha256"] = summary.digest(path)

    def test_complete_inventory_retains_failure_and_unexecuted_results(self):
        report = self.run_summary()
        self.assertEqual(report["required_review_outcomes"], "passed")
        self.assertFalse(report["all_recorded_checks_passed"])
        observed = {r["id"]: r for r in report["observations"]}
        self.assertEqual(observed["attention_performance"]["result"], "failed")
        self.assertEqual(observed["attention_performance"]["disposition"], "deferred")
        self.assertEqual(observed["legacy_gptq"]["result"], "failed")
        self.assertEqual(observed["main_cpu_matrix"]["result"], "not_executed")

    def test_candidate_is_never_certified_by_historical_evidence(self):
        snapshot = summary.read_evidence(self.base, self.data["execution_source"])
        status = summary.candidate_status(REPOSITORY, snapshot)
        self.assertEqual(status["real_model_acceptance"], "not_verified")
        self.assertEqual(status["matches_historical_source"], not status["changed_files"])

    def test_missing_or_duplicate_required_evidence_rejected(self):
        for items in [self.data["required"][:-1], self.data["required"][:-1] + self.data["required"][:1]]:
            with self.subTest(ids=[r["id"] for r in items]):
                self.data["required"] = items
                with self.assertRaisesRegex(ValueError, "required evidence"):
                    self.run_summary()

    def test_modified_evidence_rejected(self):
        path = self.base / self.data["required"][0]["path"]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.run_summary()

    def test_wrong_source_rejected_even_with_updated_digest(self):
        item = self.data["required"][0]
        self.edit_review(item, lambda r: r.update(head="0" * 40))
        with self.assertRaisesRegex(ValueError, "wrong source"):
            self.run_summary()

    def test_required_failure_is_not_reclassified(self):
        item = next(r for r in self.data["required"] if r["id"] == "f16_kv")
        self.edit_review(item, lambda r: r.update(passed=False))
        report = self.run_summary()
        self.assertEqual(report["required_review_outcomes"], "failed")

    def test_required_evidence_cannot_be_deferred(self):
        self.data["required"][0]["disposition"] = "deferred"
        with self.assertRaisesRegex(ValueError, "not skipped or deferred"):
            self.run_summary()

    def test_smoke_cannot_be_relabelled_full(self):
        item = next(r for r in self.data["required"] if r["id"] == "model_smoke")
        self.edit_review(item, lambda r: r["scope"].update(scope="full"))
        with self.assertRaisesRegex(ValueError, "not full"):
            self.run_summary()

    def test_performance_failure_cannot_be_relabelled_passed(self):
        item = next(r for r in self.data["observations"] if r["id"] == "attention_performance")
        self.edit_review(item, lambda r: r.update(qualified_to_merge=True))
        with self.assertRaisesRegex(ValueError, "not preserved"):
            self.run_summary()

    def test_evidence_cannot_escape_inventory(self):
        self.data["required"][0]["path"] = "../outside.json"
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.run_summary()

    def test_cli_invalid_inventory_replaces_stale_positive_output(self):
        self.data["required"][0]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(self.data))
        output = Path(self.temp.name) / "output.json"
        output.write_text('{"required_review_outcomes":"passed"}')
        process = subprocess.run([sys.executable, str(REPOSITORY / "scripts/acceptance_summary.py"),
                                  "--manifest", str(self.manifest), "--repository", str(REPOSITORY),
                                  "--output", str(output)], capture_output=True, text=True)
        self.assertEqual(process.returncode, 2)
        self.assertEqual(json.loads(output.read_text())["required_review_outcomes"], "not_verified")

    def test_source_changes_and_new_tracked_files_rejected(self):
        repo = Path(self.temp.name) / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        source = repo / "Cargo.toml"
        source.write_text("fixture source")
        subprocess.run(["git", "-C", str(repo), "add", "Cargo.toml"], check=True)
        snapshot = {"roots": list(summary.SOURCE_ROOTS), "files": {"Cargo.toml": summary.digest(source)}}
        summary.verify_execution_source(repo, snapshot)
        source.write_text("changed source")
        with self.assertRaisesRegex(ValueError, "source changed"):
            summary.verify_execution_source(repo, snapshot)
        source.write_text("fixture source")
        added = repo / "Cargo.lock"
        added.write_text("new tracked file")
        subprocess.run(["git", "-C", str(repo), "add", "Cargo.lock"], check=True)
        with self.assertRaisesRegex(ValueError, "file set changed"):
            summary.verify_execution_source(repo, snapshot)


if __name__ == "__main__":
    unittest.main()
