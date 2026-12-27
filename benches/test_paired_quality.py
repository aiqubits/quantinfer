"""The Rust test runs in the package directory, the verifier in the workspace."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from paired_quality import compare


class QualityPair(unittest.TestCase):
    def setUp(self):
        self.control = dict(variant='q4_ggml', status='passed', quality_status='passed',
                            artifact_verification_complete=True, failures=[], source_commit='ref',
                            artifact_sha256='a', reference_sha256='b', test_executable_sha256='c',
                            effective_isa='Avx512', effective_threads=1, inventory={'w': 'q4'},
                            baseline={'correct': 22}, protocol={'version': 1}, perplexity_ratio=1.12,
                            actual={'correct': 22, 'token_normalized_correct': 23})
        self.test = dict(self.control, variant='q4_vnni')

    def test_absolute_paths_cross_working_directories(self):
        root = Path(__file__).resolve().parents[1]
        workflow = (root / '.github/workflows/qwen3-task-quality.yml').read_text()
        self.assertIn('CONTROL_REPORT: ${{ github.workspace }}/control.json', workflow)
        self.assertIn('QUANTINFER_QWEN3_TASK_REPORT="$CONTROL_REPORT"', workflow)
        with tempfile.TemporaryDirectory() as work:
            paths = [Path(work) / name for name in ('control.json', 'task-quality.json')]
            for path, row in zip(paths, (self.control, self.test)):
                path.write_text(json.dumps(row))
            subprocess.run([sys.executable, root / 'benches/paired_quality.py', *paths],
                           cwd=root / 'crates/quantinfer', check=True, capture_output=True)

    def test_incomplete_or_changed_pair_fails(self):
        for change in (dict(artifact_sha256='other'), dict(effective_threads=2),
                       dict(status='failed'), dict(quality_status='failed'),
                       dict(failures=['correct']), dict(artifact_verification_complete=False)):
            with self.assertRaises(ValueError):
                compare(self.control, dict(self.test, **change))
