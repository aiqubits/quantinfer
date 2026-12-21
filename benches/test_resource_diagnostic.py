"""Resource diagnostics retain identities, unavailable observations and every sample."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from resource_diagnostic import (PHASES, REFERENCE_KIND, diagnostic_pair, perf_command,
                                 perf_rows, prepare_overlay, probe_perf, validate_phases, observer_patch)
from workload import MEMORY, TIMINGS, digest


def phases():
    records = []
    for i, name in enumerate(PHASES):
        before = {"pid": 42, "started_ticks": 100, "user_ticks": 10 + i * 10,
                  "system_ticks": 5 + i * 5, "minor_page_faults": i * 4, "major_page_faults": 0}
        after = {**before, "user_ticks": before["user_ticks"] + 2,
                 "system_ticks": before["system_ticks"] + 1,
                 "minor_page_faults": before["minor_page_faults"] + 2}
        records.append({"phase": name, "wall_seconds": .01,
                        "before": {"status": "observed", "counters": before},
                        "after": {"status": "observed", "counters": after},
                        "delta": {"status": "observed", "user_ticks": 2, "system_ticks": 1,
                                  "cpu_seconds": .03, "minor_page_faults": 2, "major_page_faults": 0}})
    return {"diagnostics": {"phase_resources": {"schema_version": 1, "source": "/proc/self/stat",
            "clock_ticks_per_second": {"status": "observed", "value": 100}, "phases": records}}}


def executable(path, code):
    path.write_text("#!/usr/bin/env python3\n" + code)
    path.chmod(0o700)
    return path


class DiagnosticTests(unittest.TestCase):
    def test_encoded_patch_retains_exact_previously_verified_reference_overlay(self):
        import hashlib
        self.assertEqual(hashlib.sha256(observer_patch()).hexdigest(),
                         "e3d8a2db531f055d978349bb3decf7025144461452453dd2dce2ba3354f074db")

    def test_perf_preserves_large_counts_units_multiplexing_and_unavailable_states(self):
        rows = perf_rows("# header\n18446744073709551615;;cycles:u;10;12.50\n"
                         "0;;instructions:u;10;100.00\n<not counted>;;ref-cycles:u;0;0.00\n"
                         "<not supported>;;cycles;0;0\n;;;extra metric\n")
        self.assertEqual(rows[0]["value_text"], "18446744073709551615")
        self.assertEqual(rows[0]["fields"][4], "12.50")
        self.assertEqual([r["status"] for r in rows], ["counted", "counted", "unavailable", "unavailable", "unparsed"])
        self.assertEqual(rows[1]["value_text"], "0")
        command = perf_command("/perf", Path("/out.csv"), ["/cli", "generate", "--threads", "2"])
        self.assertEqual(command[command.index("--") + 1:], ["/cli", "generate", "--threads", "2"])
        self.assertIn("--no-scale", command)
        self.assertNotIn("--no-inherit", command)

    def test_perf_permission_failure_is_retained_without_becoming_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            denied = executable(root / "denied", "import sys\nprint('No permission',file=sys.stderr)\nsys.exit(255)\n")
            plan = probe_perf(root / "probes", [str(denied)])
            self.assertEqual(plan["status"], "unavailable")
            self.assertIsNone(plan["executable"])
            self.assertEqual(plan["attempts"][0]["exit_code"], 255)
            self.assertEqual(plan["attempts"][0]["rows"], [])
            self.assertIn("No permission", (root / "probes/probe-0.log").read_text())
            self.assertEqual(probe_perf(root / "absent", [])["status"], "unavailable")

    def test_perf_probe_selects_only_usable_hardware_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            supported = executable(root / "perf", """import pathlib,sys
pathlib.Path(sys.argv[sys.argv.index('-o')+1]).write_text('123;;cycles:u;100;50.00\\n')
""")
            plan = probe_perf(root / "probes", [str(supported)])
            self.assertEqual(plan["status"], "observed")
            self.assertEqual(plan["attempts"][0]["rows"][0]["fields"][4], "50.00")

    def test_phase_math_units_reset_and_coverage_cannot_be_fabricated(self):
        self.assertTrue(validate_phases(phases()))
        for change in ("delta", "pid", "backwards", "units", "phase"):
            data = phases()
            trace = data["diagnostics"]["phase_resources"]
            row = trace["phases"][0]
            if change == "delta": row["delta"]["user_ticks"] = 0
            elif change == "pid": row["after"]["counters"]["pid"] += 1
            elif change == "backwards": row["after"]["counters"]["system_ticks"] = 0
            elif change == "units": trace["clock_ticks_per_second"]["value"] = 250
            else: trace["phases"].pop()
            with self.assertRaises(ValueError, msg=change):
                validate_phases(data)
        data = phases()
        row = data["diagnostics"]["phase_resources"]["phases"][0]
        row["before"] = {"status": "unavailable", "reason": "procfs absent"}
        row["delta"] = {"status": "unavailable", "reason": "snapshot absent"}
        self.assertFalse(validate_phases(data))

    def test_reference_overlay_never_changes_backend_and_failed_patch_stops_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "reference"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()
            git("init", "-q")
            git("config", "user.name", "fixture")
            git("config", "user.email", "fixture@example.invalid")
            names = ["apps/quantinfer-cli/src/commands/generate.rs", "apps/quantinfer-cli/src/commands/mod.rs"]
            for name in [*names, "backends/cpu/algorithm"]:
                p = repo / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("original\n")
            git("add", "."); git("commit", "-qm", "fixture")
            base = git("rev-parse", "HEAD")
            observer = root / "observer.rs"; observer.write_text("diagnostic observer\n")
            for name in names: (repo / name).write_text("original\nobserver hook\n")
            patch = root / "observer.patch"
            patch.write_text(subprocess.check_output(["git", "diff"], cwd=repo, text=True))
            git("restore", ".")
            invalid = root / "invalid.patch"; invalid.write_text("invalid patch\n")
            with self.assertRaises(subprocess.CalledProcessError):
                prepare_overlay(repo, invalid, observer, root / "failed.json", base)
            self.assertEqual(json.loads((root / "failed.json").read_text())["status"], "preparation_error")
            self.assertEqual(git("status", "--porcelain"), "")
            result = prepare_overlay(repo, patch, observer, root / "prepared.json", base)
            self.assertTrue(result["not_an_acceptance_reference"])
            self.assertEqual((repo / "backends/cpu/algorithm").read_text(), "original\n")
            self.assertEqual(len(result["overlay_files"]), 3)
            with self.assertRaises(ValueError):
                prepare_overlay(repo, patch, observer, root / "prepared.json", base)

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux affinity")
    def test_eight_process_diagnostics_keep_original_order_and_never_claim_acceptance(self):
        self.run_pair_fixture(fail=False)

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux affinity")
    def test_failed_child_is_retained_and_never_retried_for_green(self):
        self.run_pair_fixture(fail=True)

    def run_pair_fixture(self, fail):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = {key: 100 for key in (*TIMINGS, *MEMORY, "kv_cache_bytes", "kv_cache_capacity_bytes")}
            metrics.update(decode_tokens=8, max_sequence_length=18, prefill_chunk_size=2,
                           cpu_execution={"requested_isa": "Scalar", "effective_isa": "Scalar",
                                          "requested_threads": 1, "effective_threads": 1,
                                          "matmul_dispatch": [{"isa": "Scalar", "layout": "row_major"}]})
            cli = executable(root / "cli", """import hashlib,json,pathlib,sys
def arg(k):return sys.argv[sys.argv.index(k)+1]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
require_flag='--trace-phase-resources'
assert require_flag in sys.argv
name=pathlib.Path(arg('--profile-report')).name
""" + ("sys.exit(7)\n" if fail else "") + """
profile=""" + repr(phases()) + """
profile.update(schema_version=1,metrics=""" + repr(metrics) + """,
 artifact_sha256=sha(arg('--input')),artifact_digest_scope='whole_file',cli_sha256=sha(sys.argv[0]))
pathlib.Path(arg('--profile-report')).write_text(json.dumps(profile))
print('generated_tokens=[0,1,2,3,4,5,6,7]')
""")
            model = root / "model"; model.write_bytes(b"synthetic fixture, not model acceptance")
            output = root / "samples"; output.mkdir()
            report = {"diagnostic_only": True, "acceptance_result": None, "samples": []}
            save = lambda: (root / "result.json").write_text(json.dumps(report))
            kwargs = dict(current=cli, reference=cli, model=model, case={"tokens": [1, 2], "threads": 1},
                          tokens=list(range(8)), cpus=[min(os.sched_getaffinity(0))],
                          directory=output, report=report, save=save, plan={"status": "unavailable"})
            if fail:
                with self.assertRaises(subprocess.CalledProcessError): diagnostic_pair(**kwargs)
                self.assertEqual(len(report["samples"]), 1)
                self.assertEqual(report["samples"][0]["status"], "error")
                process = json.loads(next(output.glob("*.process.json")).read_text())
                self.assertEqual((process["outcome"], process["returncode"]), ("nonzero_exit", 7))
            else:
                diagnostic_pair(**kwargs)
                expected = []
                for i in range(4):
                    order = [REFERENCE_KIND, "current"] if i % 2 == 0 else ["current", REFERENCE_KIND]
                    expected += [f"{k}-{'warmup' if i==0 else i}" for k in order]
                self.assertEqual([x["label"] for x in report["samples"]], expected)
                self.assertEqual(sum(x["warmup"] for x in report["samples"]), 2)
                self.assertTrue(all(x["phase_cpu_observed"] for x in report["samples"]))
                self.assertEqual(len(report["samples"]), 8)
                self.assertNotIn("passed", report)
                self.assertIsNone(report["acceptance_result"])
                for sample in report["samples"]:
                    for name, sha in sample["files"].items():
                        self.assertEqual(digest(output / name), sha)


if __name__ == "__main__":
    unittest.main()
