"""Offline fixtures for the same reference replay used by the quality and benchmark jobs."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paired_quality import main
from quality_replay import ROOT, digest, replay, token_digest
from test_paired_quality import q4_report


def fixture(path, extended=False):
    name = 'protocol-extended.json' if extended else 'protocol.json'
    frozen = (ROOT / 'tests/fixtures/qwen3-quality' / name).read_bytes()
    protocol = json.loads(frozen)
    count = protocol['selection']['piqa_samples']
    n = protocol['selection']['predicted_perplexity_tokens']
    tokens = list(range(n + 1))
    windows = [tokens[i:i+129] for i in range(0, n, 128)]
    tasks = [dict(index=i, label=0, context_tokens=[2] * 129, choices=[[3], [4, 5]]) for i in range(count)]
    ids = dict(piqa=token_digest(tasks), perplexity=token_digest(tokens))
    losses = [[1.] * 128 for _ in windows]
    pair = [[2.], [1., 1.]]
    common = dict(protocol=protocol, protocol_sha256=digest(frozen), source_commit='ref')
    reference = dict(common, status='reference_complete', token_inputs_sha256=ids, perplexity_windows=windows,
                     driver_sha256=digest((ROOT / 'tests/conformance/qwen3_task_reference.py').read_bytes()),
                     model_manifest_sha256=digest((ROOT / protocol['model_manifest']).read_bytes()),
                     tasks=[dict(t, reference_nll=pair) for t in tasks], perplexity_nll=losses)
    path.write_text(json.dumps(reference))
    questions = [dict(index=i, label=0, choice_lengths=[1, 2], nll=[2., 2.], token_normalized_nll=[2., 1.],
                      prediction=0, token_normalized_prediction=1) for i in range(count)]
    summary = dict(correct=count, token_normalized_correct=0, questions=questions, predicted_perplexity_tokens=n,
                   mean_nll=1., perplexity=math.e)
    rows = []
    for variant in ['q4_ggml', 'q4_vnni']:
        row = q4_report(variant, chunks=count, tokens=n)
        full = 196 * (n // 128 + 3 * count)
        online = variant == 'q4_vnni'
        row.update(common, cohort='extended' if extended else 'standard', reference_sha256=digest(path.read_bytes()),
                   test_source_sha256=digest((ROOT / 'crates/quantinfer/tests/qwen3_task_quality.rs').read_bytes()),
                   actual=deepcopy(summary), baseline=summary, perplexity_token_nll=deepcopy(losses),
                   task_token_nll=[deepcopy(pair) for _ in tasks], maximum_independent_token_nll_error=0.,
                   perplexity_ratio=1., eligible_prefill_projections=196 * (n // 128 + count),
                   online_attention=online, online_query_rows=28 * (n + count * 128) if online else 0,
                   strict_q4_panel_calls=0 if online else full - count * 5, vnni_q4_panel_calls=full if online else 0,
                   integer_projection_calls=[0] * 4, compact_projection_calls=0, fused_float_calls=0,
                   k_input_batches=0, k_panel_rows=0, q4_k_panel_rows=0, q5_panel_rows=0, q6_panel_rows=0,
                   f32_panel_calls=0)
        rows.append(row)
    return rows


class ReferenceReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'reference.json'
        self.rows = fixture(self.path)

    def test_cli_checks_independent_scores_even_when_status_is_passed(self):
        paths = [self.path.parent / name for name in ['control.json', 'task-quality.json']]
        for row, path in zip(self.rows, paths):
            path.write_text(json.dumps(row))
        with patch.dict(os.environ, QUANTINFER_QWEN3_TASK_REFERENCE=str(self.path), GITHUB_SHA='ref',
                        QUANTINFER_QWEN3_AVX2_ONLY='false'):
            main(paths)
            self.rows[1]['task_token_nll'][0][1][1] += .5
            paths[1].write_text(json.dumps(self.rows[1]))
            with self.assertRaisesRegex(ValueError, 'PIQA NLL'):
                main(paths)

    def test_extended_includes_ties_and_chunk_boundaries(self):
        rows = fixture(self.path, extended=True)
        replay(self.path, rows)
        rows[0]['baseline']['questions'][-1]['prediction'] = 1
        with self.assertRaisesRegex(ValueError, 'prediction'):
            replay(self.path, rows)

    def test_mismatched_source_and_shared_input_mutation(self):
        with self.assertRaises(ValueError):
            replay(self.path, self.rows, revision='other')
        reference = json.loads(self.path.read_bytes())
        reference['tasks'][1]['choices'][0][0] += 1
        self.path.write_text(json.dumps(reference))
        for row in self.rows:
            row['reference_sha256'] = digest(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, 'changed piqa'):
            replay(self.path, self.rows)

    def test_rejects_missing_or_nonfinite_losses_and_inconsistent_totals(self):
        for change in (dict(perplexity_token_nll=[[1.] * 128] * 7), dict(task_token_nll=[]),
                       dict(perplexity_token_nll=[[math.nan] * 128] * 8), dict(perplexity_ratio=1.1),
                       dict(maximum_independent_token_nll_error=.2), dict(online_query_rows=28 * 1024),
                       dict(eligible_prefill_projections=196 * 8), dict(context_cache_chunks=0),
                       dict(integer_projection_calls=[0, 196, 0, 0]), dict(q5_panel_rows=1),
                       dict(test_source_sha256='other'), dict(protocol_sha256='other')):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                replay(self.path, [self.rows[0], dict(self.rows[1], **change)])

    def test_k_projection_counts_include_short_continuations_and_selected_queries(self):
        rows = self.rows
        # Eight 128-row perplexity batches and 32 tasks. Each task
        # scores a 128+1 context and one nonempty one-row continuation.
        full = (8 + 32 * 3) * 196
        panels = (8 + 32) * 128 * 196
        rows[0].update(variant='q4_k_ggml', strict_q4_panel_calls=0, q4_k_panel_rows=panels + 64 * 196 - 5 * 32 * 128)
        rows[1].update(variant='q4_k_integer', vnni_q4_panel_calls=0, integer_projection_calls=[full, 0, 0, 0],
                       k_input_batches=(8 + 32 * 3) * 112, k_panel_rows=panels)
        replay(self.path, rows)
        for field in ('k_panel_rows', 'k_input_batches', 'vnni_q4_panel_calls'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replay(self.path, [rows[0], dict(rows[1], **{field: rows[1][field] - 1})])
        rows[0]['q4_k_panel_rows'] += 128
        with self.assertRaisesRegex(ValueError, 'q4_k_panel_rows'):
            replay(self.path, rows)

    def test_f32_prefill_counts_and_independent_token_limit(self):
        full = (8 + 32 * 3) * 196
        rows = self.rows
        rows[0].update(variant='f32_ggml', strict_q4_panel_calls=0, f32_panel_calls=full - 5 * 32)
        rows[1].update(variant='f32_fma', vnni_q4_panel_calls=0, f32_panel_calls=full, fused_float_calls=40 * 196)
        replay(self.path, rows)
        rows[1]['task_token_nll'][0][1][0] += .005
        result = rows[1]['actual']['questions'][0]
        result.update(nll=[2., 2.005], token_normalized_nll=[2., 1.0025])
        rows[1]['maximum_independent_token_nll_error'] = .005
        with self.assertRaisesRegex(ValueError, 'frozen limit'):
            replay(self.path, rows)

    def test_recomputes_frozen_gate_even_for_self_consistent_summary(self):
        row = self.rows[1]
        row['perplexity_token_nll'] = [[2.] * 128 for _ in range(8)]
        row['actual'].update(mean_nll=2., perplexity=math.exp(2.))
        row.update(perplexity_ratio=math.e, maximum_independent_token_nll_error=1.)
        with self.assertRaisesRegex(ValueError, 'frozen limit'):
            replay(self.path, self.rows)
