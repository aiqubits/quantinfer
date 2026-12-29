"""The Rust test runs in the package directory, the verifier in the workspace."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from paired_quality import check_intermediate_chunk, compare, host_has_vnni, host_supports_pair, main, qualified_integer_formats


def chunk_record(variant, isa='Avx512', workers=1):
    """Synthetic state from the pinned Qwen3-0.6B cross-chunk probe."""
    if variant not in ('q4_ggml', 'f32_ggml', 'q4_k_ggml', 'q5_k_ggml', 'q6_k_ggml'):
        return None
    ids = iter(f'{i:064x}' for i in range(114))
    def state():
        return [dict(layer=i, keys_sha256=next(ids), values_sha256=next(ids)) for i in range(28)]
    paired = variant == 'q4_k_ggml' and isa == 'Avx2' and workers <= 2
    quad = variant in ('q4_k_ggml', 'q5_k_ggml') and isa == 'Avx512' and workers <= 2
    k = '_k_' in variant
    return dict(prompt_tokens=136, chunk_tokens=128, vocabulary=151936,
                selected_queries=int(workers <= 2), paired_q4_k_gemv_prefill=5 if paired else 0,
                paired_q4_k_gemv_decode=196 if paired else 0,
                quad_affine_gemv_prefill=5 if quad else 0,
                quad_affine_gemv_decode=196 if quad else 0,
                k_column_splits_prefill=191 if k and workers == 2 else 0,
                k_column_splits_decode=0,
                q4_short_by_weight=137 if variant == 'q4_ggml' and workers == 2 else 0,
                q4_short_by_column=54 if variant == 'q4_ggml' and workers == 2 else 0,
                counter='panel_rows' if k else 'panel_calls', full=26656 if k else 392,
                optimized=(25981 if workers <= 2 else 25988) if k else 387,
                logits_sha256=next(ids), continuation_sha256=next(ids),
                prefill_kv=state(), decode_kv=state())


def q4_report(variant='q4_ggml', *, chunks=0, tokens=1024):
    # One context, a one-token choice and one nonempty continuation.
    count = (tokens // 128 + 2 + chunks) * 196
    scores = dict(predicted_perplexity_tokens=tokens, questions=[dict(choice_lengths=[1, 2])])
    strict = {'q4_ggml': count - 5 * chunks, 'q4_q8_kv': count}.get(variant, 0)
    return dict(variant=variant, status='passed', quality_status='passed',
                artifact_verification_complete=True, failures=[], source_commit='ref',
                artifact_sha256='a', reference_sha256='b', test_executable_sha256='c',
                effective_isa='Avx512', effective_threads=1, inventory={'w': 'q4'},
                baseline=dict(scores, correct=22), perplexity_ratio=1.12,
                protocol=dict(selection=dict(predicted_perplexity_tokens=tokens, piqa_samples=1,
                                             perplexity_window_tokens=129, perplexity_stride=128)),
                actual=dict(scores, correct=22, token_normalized_correct=23),
                context_cache_chunks=chunks, strict_q4_panel_calls=strict,
                avx2_q4_panel_calls=count if variant == 'q4_0_integer' else 0,
                vnni_q4_panel_calls=count if variant == 'q4_vnni' else 0, amx_panels=0,
                intermediate_chunk=chunk_record(variant))


class QualityPair(unittest.TestCase):
    def setUp(self):
        self.control = q4_report()
        self.test = q4_report('q4_vnni')

    def test_q4_coverage_counts_each_context_and_nonempty_continuation(self):
        for mode in ('q4_vnni', 'q4_0_integer', 'q4_q8_kv'):
            kv = mode == 'q4_q8_kv'
            control = dict(q4_report(chunks=2), kv_storage='f32')
            candidate = dict(q4_report(mode, chunks=2), kv_storage='q8_0' if kv else 'f32')
            for row in (control, candidate):
                row['actual']['perplexity'] = 53
                row['protocol']['gates'] = dict(maximum_raw_accuracy_lost_questions=2,
                                                 maximum_token_normalized_accuracy_lost_questions=2)
            compare(control, candidate, kv_q8=kv)
            for field in ('strict_q4_panel_calls', 'vnni_q4_panel_calls', 'avx2_q4_panel_calls',
                          'amx_panels', 'context_cache_chunks'):
                for value in (None, False, candidate[field] + 1):
                    with self.subTest(mode=mode, field=field, value=value), self.assertRaises(ValueError):
                        compare(control, dict(candidate, **{field: value}), kv_q8=kv)
            active = {'q4_vnni': 'vnni_q4_panel_calls', 'q4_0_integer': 'avx2_q4_panel_calls',
                      'q4_q8_kv': 'strict_q4_panel_calls'}[mode]
            # Counts that agree with each other but omit one PIQA forward.
            with self.assertRaises(ValueError):
                compare(dict(control, strict_q4_panel_calls=11*196 - 10),
                        dict(candidate, **{active: 11*196}), kv_q8=kv)
            for change in (dict(predicted_perplexity_tokens=896), dict(questions=[]),
                           dict(questions=[dict(choice_lengths=[0, 2])]),
                           dict(questions=[dict(choice_lengths=[1, 3])])):
                with self.assertRaises(ValueError):
                    compare(control, dict(candidate, actual={**candidate['actual'], **change}), kv_q8=kv)

    def test_q4_pair_cannot_replace_the_frozen_scoring_windows(self):
        for field, value in [('piqa_samples', 0), ('predicted_perplexity_tokens', 1023),
                             ('perplexity_stride', 64), ('perplexity_window_tokens', 128)]:
            selection = {**self.control['protocol']['selection'], field: value}
            protocol = dict(selection=selection)
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(dict(self.control, protocol=protocol), dict(self.test, protocol=protocol))

    def test_strict_pair_requires_complete_disjoint_intermediate_state(self):
        import copy
        for variant in ('q4_ggml', 'f32_ggml', 'q4_k_ggml', 'q5_k_ggml', 'q6_k_ggml'):
            for isa, workers in [('Avx2', 1), ('Avx2', 2), ('Avx512', 2), ('Avx2', 3), ('Avx512', 3)]:
                report = chunk_record(variant, isa, workers)
                row = dict(self.control, effective_isa=isa, effective_threads=workers,
                           variant=variant, intermediate_chunk=report)
                check_intermediate_chunk(row)
                for field in report:
                    partial = dict(report)
                    del partial[field]
                    with self.assertRaisesRegex(ValueError, 'intermediate chunk'):
                        check_intermediate_chunk(dict(row, intermediate_chunk=partial))
                for field in ('selected_queries', 'paired_q4_k_gemv_prefill',
                              'paired_q4_k_gemv_decode', 'quad_affine_gemv_prefill',
                              'quad_affine_gemv_decode', 'k_column_splits_prefill',
                              'k_column_splits_decode', 'q4_short_by_weight', 'q4_short_by_column',
                              'optimized', 'full'):
                    wrong = dict(report, **{field: report[field] + 1})
                    with self.assertRaises(ValueError):
                        check_intermediate_chunk(dict(row, intermediate_chunk=wrong))
        report = self.control['intermediate_chunk']
        for broken in (None, dict(report, selected_queries=True), dict(report, logits_sha256='x'*64),
                       dict(report, prefill_kv=report['prefill_kv'][:-1]), dict(report, decode_kv=report['prefill_kv'])):
            with self.assertRaisesRegex(ValueError, 'intermediate chunk'):
                compare(dict(self.control, intermediate_chunk=broken), self.test)
        wrong = copy.deepcopy(self.control)
        wrong['intermediate_chunk']['prefill_kv'][4]['layer'] = 3
        with self.assertRaises(ValueError):
            compare(wrong, self.test)
        with self.assertRaises(ValueError):
            compare(self.control, dict(self.test, intermediate_chunk=report))

    def test_q4_avx2_needs_calibration_and_complete_disjoint_coverage(self):
        from llama_compare import verified_integer, verified_vnni
        control = q4_report(tokens=256)
        candidate = q4_report('q4_0_integer', tokens=256)
        compare(control, candidate)
        long_control = q4_report(chunks=2, tokens=256)
        long_candidate = q4_report('q4_0_integer', chunks=2, tokens=256)
        compare(long_control, long_candidate)
        for change in [dict(context_cache_chunks=1), dict(context_cache_chunks=True),
                       dict(avx2_q4_panel_calls=6*196 - 10)]:
            with self.assertRaises(ValueError):
                compare(long_control, {**long_candidate, **change})
        for field in ('strict_q4_panel_calls', 'avx2_q4_panel_calls', 'vnni_q4_panel_calls', 'amx_panels'):
            with self.assertRaises(ValueError):
                compare(control, dict(candidate, **{field: 1}))
            incomplete = control.copy()
            del incomplete[field]
            with self.assertRaises(ValueError):
                compare(incomplete, candidate)
        with self.assertRaises(ValueError):
            compare(dict(control, strict_q4_panel_calls=196), dict(candidate, avx2_q4_panel_calls=196))
        with self.assertRaises(ValueError):
            compare(control, dict(candidate, variant='q4_vnni'))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / 'control.json').write_text(json.dumps(control))
            (root / 'task-quality.json').write_text(json.dumps(candidate))
            args = root, 'ref', 'a', 'q4_0'
            with self.assertRaises(ValueError):
                verified_integer(*args)
            (root / 'imatrix.sha256').write_text('d' * 64 + '  imatrix.json\n')
            self.assertEqual(verified_integer(*args)['mode'], 'q8_avx2')
            with self.assertRaises(ValueError):
                verified_vnni(*args)

    def test_compact_projection_requires_matching_hardware(self):
        cpuinfo = 'flags: avx2 fma avx512f avx512bw avx512_bf16'
        for mode in ('f16_fma', 'bf16_fma', 'bf16_dot'):
            self.assertTrue(host_supports_pair(cpuinfo, online=False, vnni=False, compact=mode))
            self.assertFalse(host_supports_pair(cpuinfo + '\nflags: avx2', online=False, vnni=False,
                                                compact=mode))
            self.assertEqual(host_supports_pair(cpuinfo, online=False, vnni=False, compact=mode,
                                                avx2_only=True), mode == 'bf16_fma')
        self.assertTrue(host_supports_pair('flags: avx2 f16c fma', online=False, vnni=False, compact='f16_fma'))
        self.assertFalse(host_supports_pair('flags: avx2 avx512f', online=False, vnni=False, compact='bf16_dot'))

    def test_compact_pairs_reject_expansion_wrong_isa_and_partial_coverage(self):
        for dtype, candidate in [('f16', 'f16_fma'), ('bf16', 'bf16_fma'), ('bf16', 'bf16_dot')]:
            inventory = {f'blk.{i}.weight': dict(dtype=dtype.upper(), shape=[64, 32], output_rows=True)
                         for i in range(196)}
            control = dict(self.control, variant=dtype + '_ggml', inventory=inventory, intermediate_chunk=None,
                           actual=dict(self.control['actual'], predicted_perplexity_tokens=1024),
                           eligible_prefill_projections=9*196, compact_projection_calls=10*196,
                           native_bf16_calls=0, fused_float_calls=0, online_attention=False)
            key = 'native_bf16_calls' if candidate == 'bf16_dot' else 'fused_float_calls'
            test = dict(control, variant=candidate, **{key: 9*196})
            compare(control, test)
            from llama_compare import verified_fused
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'control.json').write_text(json.dumps(control))
                (root / 'task-quality.json').write_text(json.dumps(test))
                self.assertEqual(verified_fused(root, 'ref', 'a', dtype, candidate)['mode'], candidate)
                online = dict(test, online_attention=True, online_query_rows=1024 * 28)
                (root / 'task-quality.json').write_text(json.dumps(online))
                self.assertTrue(verified_fused(root, 'ref', 'a', dtype, candidate)['online_attention'])
                with self.assertRaises(ValueError):
                    compare(dict(control, online_attention=True, online_query_rows=1024 * 28), online)
                with self.assertRaises(ValueError):
                    compare(control, dict(online, online_query_rows=1023 * 28))
                for args in [('stale', 'a', dtype, candidate), ('ref', 'wrong', dtype, candidate),
                             ('ref', 'a', 'f32', candidate), ('ref', 'a', dtype, None)]:
                    with self.assertRaises(ValueError):
                        verified_fused(root, *args)
                if dtype == 'bf16':
                    wrong = 'bf16_dot' if candidate == 'bf16_fma' else 'bf16_fma'
                    with self.assertRaises(ValueError):
                        verified_fused(root, 'ref', 'a', dtype, wrong)
            for change in ({key: 8*196}, {key: 9*196+1}, dict(compact_projection_calls=9*196),
                           dict(eligible_prefill_projections=7*196), dict(online_attention=True),
                           dict(artifact_sha256='other')):
                with self.assertRaises(ValueError):
                    compare(control, dict(test, **change))
            with self.assertRaises(ValueError):
                compare(dict(control, **{key: 196}), test)
            if candidate == 'bf16_dot':
                with self.assertRaises(ValueError):
                    compare(dict(control, effective_isa='Avx2'), dict(test, effective_isa='Avx2'))
            inventory['blk.0.weight']['dtype'] = 'F32'
            with self.assertRaises(ValueError):
                compare(control, test)

    def test_fused_preflight_respects_avx2_ceiling(self):
        for flags, ceiling, expected in [('avx2', False, False), ('avx2 fma', True, True),
                                          ('avx2 avx512f', True, False), ('avx2 avx512f', False, True)]:
            self.assertEqual(host_supports_pair('flags: ' + flags, online=False, vnni=False,
                                                fused=True, avx2_only=ceiling), expected)

    def test_forced_avx2_checks_both_requested_and_effective_isa(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp, patch.dict(
                'os.environ', QUANTINFER_QWEN3_AVX2_ONLY='true', QUANTINFER_QWEN3_ONLINE_ATTENTION='false'):
            paths = [str(Path(temp) / name) for name in ('control.json', 'task-quality.json')]
            for key in ('requested_isa', 'effective_isa'):
                for isa in ('Avx2', 'Avx512'):
                    for path, variant in zip(paths, ('q6_k_ggml', 'q6_k_integer')):
                        row = dict(self.control, variant=variant, intermediate_chunk=chunk_record(variant, 'Avx2'),
                                   requested_isa='Avx2', effective_isa='Avx2')
                        row[key] = isa
                        Path(path).write_text(json.dumps(row))
                    if isa == 'Avx2':
                        main(paths)
                    else:
                        with self.assertRaisesRegex(ValueError, 'requested AVX2'):
                            main(paths)

    def test_strict_and_fused_float_evidence(self):
        from llama_compare import verified_fused, verify_dispatch
        gate = dict(gates=dict(maximum_f32_token_nll_error=.01))
        control = dict(self.control, variant='f32_ggml', maximum_independent_token_nll_error=.001,
                       protocol=gate, fused_float_calls=0)
        fused = dict(control, variant='f32_fma', intermediate_chunk=None, fused_float_calls=8*196,
                     actual=dict(control['actual'], predicted_perplexity_tokens=1024))
        compare(control, fused)
        for change in (dict(fused_float_calls=0), dict(fused_float_calls=7*196),
                       dict(fused_float_calls=8*196+1), dict(maximum_independent_token_nll_error=.02)):
            with self.assertRaises(ValueError):
                compare(control, dict(fused, **change))
        with self.assertRaises(ValueError):
            compare(dict(control, fused_float_calls=196), fused)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'control.json').write_text(json.dumps(control))
            (root / 'task-quality.json').write_text(json.dumps(fused))
            self.assertEqual(verified_fused(root, 'ref', 'a', 'f32')['mode'], 'fused')
            for args in [('ref', 'a', 'q4_0'), ('other', 'a', 'f32'), ('ref', 'b', 'f32')]:
                with self.assertRaises(ValueError):
                    verified_fused(root, *args)
        cpu = dict(effective_isa='Avx2', effective_threads=1, prefill_float_tile_calls=196,
                   prefill_f32_panel_calls=196, decode_f32_panel_calls=8*196,
                   prefill_fused_float_calls=196, decode_row_gemv_calls=8*196)
        verify_dispatch(cpu, 'f32', 'fused', 26, 8)
        for change in (dict(prefill_fused_float_calls=195), dict(decode_fused_float_calls=1)):
            with self.assertRaises(ValueError):
                verify_dispatch(dict(cpu, **change), 'f32', 'fused', 26, 8)
        with self.assertRaises(ValueError):
            verify_dispatch(cpu, 'f32', 'strict', 26, 8)
        online = dict(isa='Avx2', kernel='gqa_online_4x2', query_rows=24*28)
        verify_dispatch(dict(cpu, gqa_online=online), 'f32', 'fused', 26, 8, online=True)

    def test_integer_matrix_qualifies_each_completed_pair_independently(self):
        def job(name, result='success'):
            return dict(name=name, head_sha='abc', status='completed', conclusion=result)

        def eligible(rows):
            return qualified_integer_formats(dict(total_count=len(rows), jobs=rows), 'abc')

        jobs = [job('reference'), job('quality (q8_0_integer)'), job('quality (q6_k_integer)'),
                job('quality (q4_k_integer)', 'failure'), job('quality (q5_k_integer)', 'failure')]
        self.assertEqual(eligible([*jobs, job('integer-formats', None)]), ['q6_k', 'q8_0'])
        self.assertEqual(eligible([jobs[0], *[dict(row, conclusion='skipped') for row in jobs[1:]]]), [])
        self.assertEqual(eligible([dict(row, conclusion='success') for row in jobs]),
                         ['q4_k', 'q5_k', 'q6_k', 'q8_0'])
        for rows in [jobs[1:], jobs[:-1], jobs + [jobs[1]], [job('reference', 'failure'), *jobs[1:]],
                     [*jobs[:-1], dict(jobs[-1], head_sha='old')],
                     [*jobs[:-1], dict(jobs[-1], status='in_progress')]]:
            with self.assertRaises(ValueError):
                eligible(rows)
        with self.assertRaises(ValueError):
            qualified_integer_formats(dict(total_count=10, jobs=jobs), 'abc')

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

    def test_online_pair_checks_each_cpu_and_never_substitutes_the_kv_candidate(self):
        self.assertTrue(host_has_vnni('flags : avx2 fma avx_vnni', online=True))
        self.assertFalse(host_has_vnni('flags : avx2 fma', online=True))
        self.assertTrue(host_supports_pair('flags : avx2 fma', online=True, vnni=False))
        self.assertFalse(host_supports_pair('flags : avx2 fma\nflags : avx2', online=True, vnni=False))
        self.assertTrue(host_supports_pair('flags : avx2', online=False, vnni=False))
        for isa in ['Avx2', 'Avx512', 'Scalar']:
            control = dict(self.control, effective_isa=isa, variant='q6_k_ggml',
                           intermediate_chunk=chunk_record('q6_k_ggml', isa))
            online = dict(control, variant='q6_k_integer', online_attention=True, intermediate_chunk=None,
                          online_query_rows=1024*28, actual=dict(control['actual'], predicted_perplexity_tokens=1024))
            if isa == 'Scalar':
                with self.assertRaises(ValueError):
                    compare(control, online)
            else:
                compare(control, online)
            with self.assertRaises(ValueError):
                compare(dict(control, variant='q4_ggml', kv_storage='f32'),
                        dict(online, variant='q4_q8_kv', kv_storage='q8_0'), kv_q8=True)

    def test_online_attention_requires_real_candidate_dispatch(self):
        self.assertFalse(host_has_vnni('flags : avx2 avx_vnni', online=True))
        self.assertTrue(host_has_vnni('flags : avx2 avx512f avx512vl avx512_vnni', online=True))
        actual = dict(self.test['actual'], predicted_perplexity_tokens=1024)
        candidate = dict(self.test, online_attention=True, online_query_rows=1024*28, actual=actual)
        compare(self.control, candidate)
        for changes in [dict(online_attention=False), dict(online_attention='true'),
                        dict(online_query_rows=True), dict(online_query_rows=1024*28+1),
                        dict(online_query_rows=1016*28)]:
            with self.assertRaises(ValueError):
                compare(self.control, dict(candidate, **changes))
        with self.assertRaises(ValueError):
            compare(dict(candidate, variant='q4_ggml'), candidate)

    def test_incomplete_or_changed_pair_fails(self):
        for change in (dict(artifact_sha256='other'), dict(effective_threads=2),
                       dict(status='failed'), dict(quality_status='failed'),
                       dict(failures=['correct']), dict(artifact_verification_complete=False)):
            with self.assertRaises(ValueError):
                compare(self.control, dict(self.test, **change))

    def test_runner_capabilities_and_missing_report(self):
        wide = 'flags : avx2 avx512f avx512vl avx512_vnni'
        narrow = 'flags : avx2 avx_vnni'
        self.assertTrue(host_has_vnni(wide + '\n' + narrow))
        for host in ('', 'flags : avx2', 'flags : avx512_vnni avx2', wide + '\nflags : avx2'):
            self.assertFalse(host_has_vnni(host))
        with tempfile.TemporaryDirectory() as work:
            first = Path(work) / 'control.json'
            first.write_text(json.dumps(self.control))
            with self.assertRaisesRegex(SystemExit, 'VNNI candidate report is missing'):
                main([first, Path(work) / 'missing.json'])
            first.write_text(json.dumps(dict(self.control, variant='q6_k_ggml')))
            with self.assertRaisesRegex(SystemExit, 'activation candidate report is missing'):
                main([first, Path(work) / 'missing.json'])

    def test_pinned_avx2_kv_verifies_control_and_candidate(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp, patch.dict(
                'os.environ', QUANTINFER_QWEN3_AVX2_ONLY='true', QUANTINFER_QWEN3_ONLINE_ATTENTION='false'):
            paths = [Path(temp) / name for name in ('control.json', 'task-quality.json')]
            for path, variant, storage in zip(paths, ('q4_ggml', 'q4_q8_kv'), ('f32', 'q8_0')):
                row = q4_report(variant, chunks=1)
                row.update(kv_storage=storage, requested_isa='Avx2', effective_isa='Avx2',
                           intermediate_chunk=chunk_record(variant, 'Avx2'))
                row['protocol']['gates'] = dict(maximum_raw_accuracy_lost_questions=2,
                                                maximum_token_normalized_accuracy_lost_questions=2)
                row['actual']['perplexity'] = 50
                path.write_text(json.dumps(row))
            args = ['--kv-q8', *paths]
            main(args)
            for path in paths:
                original = path.read_text()
                for key in ('requested_isa', 'effective_isa'):
                    path.write_text(json.dumps({**json.loads(original), key: 'Avx512'}))
                    with self.assertRaisesRegex(ValueError, 'requested AVX2'):
                        main(args)
                path.write_text(original)

    def test_q8_kv_is_separate_from_activation_quality(self):
        control = dict(self.control, kv_storage='f32', actual=dict(self.control['actual'], perplexity=50),
                       protocol={**self.control['protocol'], 'gates': {'maximum_raw_accuracy_lost_questions': 2,
                                           'maximum_token_normalized_accuracy_lost_questions': 2}})
        candidate = dict(control, variant='q4_q8_kv', kv_storage='q8_0', intermediate_chunk=None,
                         actual=dict(control['actual'], perplexity=51))
        compare(control, candidate, kv_q8=True)
        with self.assertRaises(ValueError):
            compare(control, candidate)
        with self.assertRaises(ValueError):
            compare(control, dict(candidate, variant='q4_vnni'))
        for changes in [dict(kv_storage='f32'), dict(variant='q4_vnni'), dict(artifact_sha256='other')]:
            with self.assertRaises(ValueError):
                compare(control, dict(candidate, **changes), kv_q8=True)
        for change in [dict(correct=19), dict(token_normalized_correct=20),
                       dict(perplexity=51.001), dict(perplexity=float('nan'))]:
            with self.assertRaises(ValueError):
                compare(control, dict(candidate, actual=dict(candidate['actual'], **change)), kv_q8=True)

    def test_no_cross_format_integer_evidence(self):
        for name in ('q4_k', 'q5_k', 'q6_k', 'q8_0'):
            control = dict(self.control, variant=name + '_ggml', intermediate_chunk=chunk_record(name + '_ggml'))
            candidate = dict(self.test, variant=name + '_integer')
            compare(control, candidate)
            with self.assertRaises(ValueError):
                compare(control, self.test)
            with self.assertRaises(ValueError):
                compare(self.control, candidate)
