"""Cross-runtime speed observations are separate from bit-exact native gates."""
import copy
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from llama_compare import LLAMA, METRICS, summarize
from test_paired_quality import chunk_record, q4_report


class ComparisonTests(unittest.TestCase):
    def test_tied_head_checks_physical_storage_and_every_phase(self):
        from llama_compare import verify_tied_head
        for isa in ('Avx2', 'Avx512'):
            for count in (8, 128):
                head = dict(isa=isa, kernel='tied_bf16_128', calls=1)
                cpu = dict(effective_isa=isa, tied_bf16_bytes=311164928,
                           tied_bf16_prefill=head, tied_bf16_decode=dict(head, calls=count))
                row = dict(cpu_execution=cpu, shared_lm_head_bytes=622329856)
                verify_tied_head(row, count)
                with self.assertRaises(ValueError):
                    verify_tied_head(dict(row, shared_lm_head_bytes=0), count)
                for change in [dict(effective_isa='Scalar'), dict(tied_bf16_bytes=0),
                               dict(tied_bf16_prefill=None), dict(independent_bf16_decode=head),
                               dict(shared_f32_decode=dict(calls=1)),
                               dict(tied_bf16_prefill=dict(head, calls=True)),
                               dict(tied_bf16_prefill=dict(head, isa='Scalar')),
                               dict(tied_bf16_decode=dict(head, calls=count - 1)),
                               dict(tied_bf16_decode=dict(head, calls=count, kernel='f32_output_dot'))]:
                    with self.assertRaises(ValueError):
                        verify_tied_head(dict(row, cpu_execution={**cpu, **change}), count)

    def test_ordered_attention_counts_short_wide_tiles_and_narrow_continuations(self):
        from llama_compare import verify_attention
        decode = dict(kernel='gqa_1x2', isa='Avx512', calls=224, query_rows=224)
        small = dict(kernel='gqa_4x2', isa='Avx2', query_rows=24 * 28)
        cpu = dict(effective_isa='Avx512', gqa_prefill=small, gqa_decode=decode)
        verify_attention(cpu, 26, 8, 2, online=False, pre_short_wide_reference=True)
        with self.assertRaises(ValueError):
            verify_attention(cpu, 26, 8, 2, online=False)
        short = dict(effective_isa='Avx512', gqa_decode=decode,
                     gqa_prefill_wide=dict(kernel='gqa_8x2', isa='Avx512', query_rows=24 * 28))
        verify_attention(short, 26, 8, 2, online=False)
        with self.assertRaises(ValueError):
            verify_attention(short, 26, 8, 2, online=False, pre_short_wide_reference=True)
        wide = dict(kernel='gqa_8x2', isa='Avx512', query_rows=128 * 28)
        mixed = dict(cpu, gqa_prefill_wide=wide)
        verify_attention(mixed, 154, 8, 1, online=False)
        for key in ('gqa_prefill', 'gqa_prefill_wide', 'gqa_decode'):
            broken = copy.deepcopy(mixed)
            broken[key]['query_rows'] -= 1
            with self.assertRaises(ValueError):
                verify_attention(broken, 154, 8, 1, online=False)
            del broken[key]
            with self.assertRaises(ValueError):
                verify_attention(broken, 154, 8, 1, online=False)
        with self.assertRaises(ValueError):
            verify_attention(mixed, 154, 8, 1, online=True)

    def test_online_attention_verifies_decode_calls_and_grouped_rows(self):
        from llama_compare import verify_attention
        cpu = dict(effective_isa='Avx2', grouped_gqa_rows=224,
                   gqa_online=dict(kernel='gqa_online_4x2', isa='Avx2', query_rows=2048 * 28),
                   gqa_decode=dict(kernel='gqa_1x2', isa='Avx2', calls=224, query_rows=224))
        verify_attention(cpu, 2048, 8, 2, online=True)
        for change in [dict(grouped_gqa_rows=0), dict(gqa_prefill={}),
                       dict(gqa_decode=dict(cpu['gqa_decode'], calls=223))]:
            with self.assertRaises(ValueError):
                verify_attention(dict(cpu, **change), 2048, 8, 2, online=True)

    def test_avx2_pair_rejects_wider_builds_and_projection_only_dispatch(self):
        from llama_compare import require_avx2_backend, verify_avx2_reference
        features = 'CPU : AVX = 1 | AVX2 = 1 | FMA = 1 | F16C = 1 | BMI2 = 1 | '
        verify_avx2_reference(features)
        for extra in ('AVX512', 'AVX512_VNNI', 'AMX_INT8', 'AVX_VNNI'):
            with self.assertRaises(ValueError):
                verify_avx2_reference(features + extra + ' = 1 | ')
        for missing in ('AVX2', 'FMA', 'F16C', 'BMI2'):
            with self.assertRaises(ValueError):
                verify_avx2_reference(features.replace(missing + ' = 1', ''))
        cpu = dict(requested_isa='Avx2', effective_isa='Avx2')
        require_avx2_backend(cpu)
        for key in cpu:
            for value in ('Avx512', 'Scalar', None):
                with self.assertRaises(ValueError):
                    require_avx2_backend({**cpu, key: value})

    def test_strict_affine_counts_rows_including_prompt_tail(self):
        from llama_compare import verify_dispatch
        for dtype, key in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows')]:
            cpu = {'effective_isa': 'Avx512', 'effective_threads': 1,
                   'paired_k_rows_prefill': 128 * 191, key + '_prefill': 128 * 191 + 196, key + '_decode': 8 * 196}
            narrow = dict(cpu, effective_isa='Avx2', paired_k_rows_prefill=0, avx2_affine_rows_prefill=128 * 191)
            cpu.update(quad_affine_gemv_prefill=196, quad_affine_gemv_decode=196 * 8)
            verify_dispatch(cpu, dtype, 'strict', 129, 8)
            if dtype == 'q4_k':
                narrow.update(paired_q4_k_gemv_prefill=196, paired_q4_k_gemv_decode=196 * 8)
            verify_dispatch(narrow, dtype, 'strict', 129, 8)
            verify_dispatch(dict(effective_isa='Scalar'), dtype, 'strict', 129, 8)
            with self.assertRaises(ValueError):
                verify_dispatch(dict(effective_isa='Avx2'), dtype, 'strict', 129, 8)
            for change in ({key + '_prefill': 128 * 196}, {key + '_decode': 0},
                           dict(effective_isa='Scalar')):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, dtype, 'strict', 129, 8)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, 'q6_k', 'strict', 129, 8)

    def test_wide_affine_checks_each_projection_in_both_phases(self):
        from llama_compare import verify_dispatch
        for dtype, key in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows')]:
            for threads in (1, 2):
                cpu = dict(effective_isa='Avx512', effective_threads=threads,
                           paired_k_rows_prefill=256 * 191, quad_affine_gemv_prefill=5,
                           quad_affine_gemv_decode=8 * 196, prefill_k_panel_row_groups=threads - 1,
                           decode_k_panel_row_groups=8 * 56 * (threads - 1))
                cpu[key + '_prefill'] = 256 * 191 + 5
                cpu[key + '_decode'] = 8 * 196
                verify_dispatch(cpu, dtype, 'strict', 256, 8)
                for field in ('quad_affine_gemv_prefill', 'quad_affine_gemv_decode'):
                    for wrong in (None, True, float(cpu[field]), cpu[field] - 1):
                        broken = dict(cpu)
                        if wrong is None:
                            del broken[field]
                        else:
                            broken[field] = wrong
                        with self.assertRaisesRegex(ValueError, '64-column'):
                            verify_dispatch(broken, dtype, 'strict', 256, 8)
                    with self.assertRaisesRegex(ValueError, '64-column'):
                        verify_dispatch({'effective_isa': 'Scalar', field: 1}, dtype, 'strict', 256, 8)

    def test_long_context_extends_all_existing_gates(self):
        from llama_compare import FIXTURE, workloads
        base = workloads(2048)
        self.assertEqual(len(base), 6)
        self.assertEqual(workloads(4096), base + [(4096, 2, 8)])
        self.assertEqual(workloads(8192), base + [(4096, 2, 8), (8192, 2, 8)])
        with self.assertRaises(ValueError):
            workloads(3072)
        self.assertEqual(len(FIXTURE['LONG_PATTERN']), 8)
        # One argument on Linux may occupy at most 32 pages, including NUL.
        self.assertLess(len(','.join(map(str, FIXTURE['LONG_PATTERN'] * 1024))), 131072)

    def test_compact_pairs_count_resident_bytes_and_arithmetic_in_each_phase(self):
        from llama_compare import COMPACT_MODES, verify_dispatch
        for mode, dtype in COMPACT_MODES.items():
            for isa in ('Avx512', 'Avx2'):
                cpu = dict(effective_isa=isa, compact_projection_bytes=880803840,
                           prefill_float_tile_calls=392, decode_row_gemv_calls=1568,
                           matmul_dispatch=[dict(dtype=dtype.upper(), layout='row_major', isa=isa,
                                                 kernel='float16_tile_f32_accumulate')])
                key = 'prefill_bf16_dot_calls' if mode == 'bf16_dot' else 'prefill_fused_float_calls'
                cpu[key] = 196  # 128 full rows plus a strict four-row tail
                if mode == 'bf16_dot' and isa == 'Avx2':
                    with self.assertRaises(ValueError):
                        verify_dispatch(cpu, dtype, mode, 132, 8)
                    continue
                verify_dispatch(cpu, dtype, mode, 132, 8)
                tail = dict(cpu, prefill_float_tile_calls=196, prefill_row_gemv_calls=196)
                verify_dispatch(tail, dtype, mode, 129, 8)
                dual = dict(tail, effective_threads=2, prefill_compact_row_groups=56,
                            decode_compact_row_groups=448)
                verify_dispatch(dual, dtype, mode, 129, 8)
                for edit in ({'prefill_compact_row_groups': 0}, {'decode_compact_row_groups': 447},
                             {'effective_threads': 1}):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**dual, **edit}, dtype, mode, 129, 8)

                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, dtype, mode, 129, 8)
                for change in ({key: 392}, {key: 0}, {'matmul_dispatch': []},
                               {'decode_float_tile_calls': 1}, {'decode_row_gemv_calls': 1567},
                               {'prefill_float_tile_calls': 391},
                               {'compact_projection_bytes': 880803838}, {'decode_bf16_dot_calls': 1},
                               {'decode_fused_float_calls': 1}, {'prefill_row_gemv_calls': 1}):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, **change}, dtype, mode, 132, 8)
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, dtype, mode, 132, 8, online=True)
                hit = dict(kernel='gqa_online_8x2' if isa == 'Avx512' else 'gqa_online_4x2',
                           isa=isa, query_rows=128 * 28)
                verify_dispatch(dict(cpu, gqa_online=hit), dtype, mode, 132, 8, online=True)
                for wrong in [dict(hit, query_rows=132 * 28), dict(hit, isa='Scalar')]:
                    with self.assertRaises(ValueError):
                        verify_dispatch(dict(cpu, gqa_online=wrong), dtype, mode, 132, 8, online=True)
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(cpu, gqa_online=hit), dtype, mode, 132, 8)

    def test_pinned_revision(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('gguf-interop', 'llama-cpu'):
            self.assertIn('ref: ' + LLAMA, (root / f'.github/workflows/{name}.yml').read_text())

    def test_warmup_excluded_divergence_and_noise_visible(self):
        samples = {name: [dict(tokens=[1, token], **dict.fromkeys(METRICS, x))
                          for x in (800, 10, 11, 12)]
                   for name, token in [('llama', 2), ('quantinfer', 3)]}
        result = summarize(samples, .01)
        self.assertTrue(result['stable'])
        self.assertEqual(result['quantinfer']['ttft_ms'], 11)
        self.assertEqual(result['first_different_token'], 1)
        self.assertFalse(summarize(samples, .02)['stable'])
        noisy = copy.deepcopy(samples)
        noisy['llama'][2]['ttft_ms'] = 20
        self.assertFalse(summarize(noisy, 0)['stable'])
        noisy['quantinfer'][1]['tokens'][0] = 42
        with self.assertRaises(ValueError):
            summarize(noisy, 0)

    @staticmethod
    def matrix(dtype='q6_k', mode='accept', latency=100., max_prompt=2048):
        from llama_compare import assess, fixed_prompt, workloads
        pairs = 5 if mode == 'accept' else 3
        cases = []
        for length, threads, count in workloads(max_prompt):
            samples = {}
            for key in ('llama', 'quantinfer'):
                samples[key] = [dict(tokens=[1] * count, ttft_ms=100.,
                                     prefill_ms=latency if key == 'quantinfer' else 100.,
                                     profile_decode_tokens_per_sec=120. if key == 'quantinfer' else 100.)
                                for _ in range(pairs + 1)]
            summary = summarize(samples, 0., pairs)
            cpus = [0, 2][:threads]
            cases.append(dict(prompt=fixed_prompt(length).copy(), threads=threads, count=count,
                              affinity=cpus, cpu_before={f'cpu{cpu}': [0]*8 for cpu in cpus},
                              cpu_after={f'cpu{cpu}': [100] + [0]*7 for cpu in cpus},
                              samples=samples, summary=summary, gate=assess(summary, length, dtype)))
        return dict(max_prompt=max_prompt, mode=mode, measured_pairs=pairs, dtype=dtype, cases=cases)

    def test_stability_diagnostics_use_timed_pairs_and_recomputed_requests(self):
        from llama_compare import assess, comparison_table, finalize
        for mode in ('diagnostic', 'accept'):
            report = self.matrix(mode=mode)
            case = report['cases'][0]
            rows = case['samples']['quantinfer']
            rows[0]['ttft_ms'] = 1000.  # warmup
            rows[1]['prefill_ms'] = 125.  # exactly at the limit
            rows[2]['profile_decode_tokens_per_sec'] = 60.
            rows[3]['ttft_ms'] = 90.
            case['summary'] = summarize(case['samples'], 0., report['measured_pairs'])
            case['gate'] = assess(case['summary'], 26, report['dtype'])
            finalize(report)
            self.assertFalse(report['accepted'])
            table = comparison_table(report)
            self.assertIn('quantinfer profile_decode_tokens_per_sec max/min 2.0000 '
                          '(pair 1 = 120.0000, pair 2 = 60.0000)', table)
            self.assertIn('quantinfer request_ms max/min 1.4607 '
                          '(pair 2 = 216.6667, pair 3 = 148.3333)', table)
            self.assertNotIn('prefill_ms max/min', table)
            self.assertNotIn('ttft_ms max/min', table)
            self.assertNotIn('llama request_ms', table)

    def test_nonfinite_derived_request_time_is_rejected(self):
        samples = self.matrix()['cases'][0]['samples']
        for row in samples['llama'][1:]:
            row['profile_decode_tokens_per_sec'] = 1e-308
        with self.assertRaisesRegex(ValueError, 'nonfinite derived request'):
            summarize(samples, 0., 5)

    def test_stability_diagnostics_distinguish_cpu_steal_from_timing_spread(self):
        from llama_compare import assess, comparison_table, finalize
        report = self.matrix()
        case = report['cases'][0]
        for steal in (1, 2):
            case['cpu_after']['cpu0'] = [100 - steal] + [0]*6 + [steal]
            case['summary'] = summarize(case['samples'], steal / 100, 5)
            case['gate'] = assess(case['summary'], 26, report['dtype'])
            finalize(report)
            table = comparison_table(report)
            if steal == 1:
                self.assertNotIn('Measurement stability', table)
                self.assertTrue(report['accepted'])
            else:
                self.assertFalse(report['accepted'])
                self.assertIn('CPU steal 2.0000% (limit 1%)', table)
                self.assertNotIn('request_ms max/min', table)

    def test_decode_acceptance_does_not_certify_slow_prefill(self):
        from llama_compare import comparison_table, finalize
        for dtype in ('q6_k', 'q8_0', 'f32', 'q4_0'):
            for mode in ('diagnostic', 'accept'):
                for latency in (110., 110.01):
                    report = self.matrix(dtype, mode, latency)
                    finalize(report)
                    self.assertEqual(report['acceptance_scope'], 'full_request' if dtype == 'q4_0' else 'decode')
                    self.assertEqual(report['accepted'], mode == 'accept' and (dtype != 'q4_0' or latency == 110.))
                    self.assertEqual(report['full_request_accepted'], mode == 'accept' and latency == 110.)
                    table = comparison_table(report)
                    self.assertEqual(table.count('prefill_ms'), 0 if latency == 110. else 6)
                    if mode == 'diagnostic':
                        self.assertNotIn('**pass**', table)
                    elif latency > 110. and dtype != 'q4_0':
                        self.assertIn('gate (decode) **pass** · Full request **fail**', table)
        with self.assertRaises(ValueError):
            finalize(dict(cases=[]))

    def test_replay_rejects_partial_or_inconsistent_comparisons(self):
        from llama_compare import comparison_table, finalize
        for maximum in (2048, 4096, 8192):
            report = self.matrix(max_prompt=maximum)
            finalize(report)
            self.assertTrue(report['full_request_accepted'])
            self.assertIn(f'| {maximum} | 2 | 8 |', comparison_table(report))
            for change in ('empty', 'missing', 'duplicate', 'prompt', 'length', 'summary', 'ticks', 'samples', 'gate'):
                stale = copy.deepcopy(report)
                case = stale['cases'][-1]
                if change == 'empty':
                    stale['cases'].clear()
                elif change == 'missing':
                    stale['cases'].pop()
                elif change == 'duplicate':
                    stale['cases'][-1] = stale['cases'][0]
                elif change == 'prompt':
                    case['prompt'][-1] += 1
                elif change == 'length':
                    for rows in case['samples'].values():
                        for row in rows:
                            row['tokens'].pop()
                elif change == 'ticks':
                    case['cpu_after']['cpu0'][7] = 2
                elif change == 'summary':
                    case['summary']['stable'] = False
                elif change == 'samples':
                    case['samples']['llama'][-1]['ttft_ms'] *= 2
                else:
                    case['gate']['passed'] = False
                with self.assertRaises(ValueError, msg=change):
                    finalize(stale)
                self.assertNotIn('accepted', stale)

    @staticmethod
    def trace_phase(steps, heads, cached=0, selected=0, split=0):
        layers = 28 * steps
        queries = layers - cached
        c = dict(rope_tables=steps, input_rms=layers, kv_append=layers, gqa=queries,
                 qkv_proj=queries-selected-split, kv_proj=cached+selected,
                 q_proj=selected+split, k_proj=split, v_proj=split,
                 qk_norm_rope=queries-selected, k_norm_rope=cached+selected, q_norm_rope=selected,
                 o_proj=queries, residual_rms=queries, gate_up_proj=queries-split, gate_proj=split,
                 up_proj=split, silu_mul=queries, down_proj=queries, residual=queries,
                 final_rms=heads, lm_head=heads)
        return {k: dict(calls=v, elapsed_ns=v*1000) for k, v in c.items() if v}

    def test_operator_trace_counts_mixed_groups_and_single_row_final_chunk(self):
        from llama_compare import verify_operator_timings
        for rows, threads, cached, selected, kv_only in (
                (128, 1, 0, 1, True), (129, 2, 1, 0, True), (130, 2, 1, 1, True),
                (130, 4, 1, 0, True), (130, 2, 0, 0, False)):
            trace = dict(prefill=self.trace_phase((rows+127)//128, 1, cached, selected, split=8),
                         decode=self.trace_phase(8, 8))
            verify_operator_timings(trace, rows, 8, threads, kv_only=kv_only)
            for op in ('k_proj', 'gate_proj', 'qk_norm_rope', 'gqa', 'kv_append'):
                bad = copy.deepcopy(trace)
                bad['prefill'][op]['calls'] -= 1
                with self.assertRaises(ValueError, msg=op):
                    verify_operator_timings(bad, rows, 8, threads, kv_only=kv_only)

    def test_operator_trace_rejects_declined_groups_counted_alongside_fallback(self):
        from llama_compare import verify_operator_timings
        trace = dict(prefill=self.trace_phase(1, 1), decode=self.trace_phase(8, 8, split=224))
        verify_operator_timings(trace, 26, 8, 1, kv_only=False)
        trace['decode']['qkv_proj'] = dict(calls=224, elapsed_ns=546)
        with self.assertRaisesRegex(ValueError, 'incomplete decode'):
            verify_operator_timings(trace, 26, 8, 1, kv_only=False)

    def test_replay_rejects_corrupt_traces_even_when_raw_and_summary_agree(self):
        from llama_compare import comparison_table, finalize
        report = self.matrix(dtype='q4_0')
        with TemporaryDirectory() as root:
            directory = Path(root)
            self.write_records(directory, report)
            finalize(report, directory)
            table = comparison_table(report)
            self.assertIn('Q/K/V + O', table)
            self.assertIn('| 26 | 1 | 8 | prefill |', table)
            self.assertIn('| 2048 | 2 | 128 | decode |', table)
            case = report['cases'][0]
            path = directory / 'trace-26-1-8.json'
            profile = json.loads(path.read_text())
            original = copy.deepcopy(case['operator_timings'])
            case['operator_timings']['prefill']['q_proj']['calls'] = True
            with self.assertRaisesRegex(ValueError, 'trace does not match'):
                finalize(report, directory)
            for phase, op, change in [
                    ('prefill', 'q_proj', dict(calls=True)), ('prefill', 'lm_head', dict(elapsed_ns=-1)),
                    ('prefill', 'gqa', dict(elapsed_ns=0)), ('prefill', 'gate_up_proj', dict(calls=27)),
                    ('decode', 'qkv_proj', dict(calls=0)), ('decode', 'rope_tables', dict(calls=7)),
                    ('decode', 'down_proj', dict(elapsed_ns=0.5)), ('decode', 'final_rms', None)]:
                edited = copy.deepcopy(original)
                if change:
                    edited[phase][op].update(change)
                else:
                    del edited[phase][op]
                case['operator_timings'] = profile['metrics']['cpu_execution']['operator_timings'] = edited
                path.write_text(json.dumps(profile))
                with self.assertRaisesRegex(ValueError, 'operator'):
                    finalize(report, directory)
                self.assertNotIn('accepted', report)

    @staticmethod
    def write_records(directory, report):
        from workload import gqa_dispatch
        report.update(host=dict(affinity=[0, 2]), llama_revision=LLAMA,
                      activation=dict(mode='strict'), require_amx=False, trace=True,
                      binary_sha256=dict(cli='binary'), gguf_sha256='model')
        for case in report['cases']:
            prompt, count, threads = case['prompt'], case['count'], case['threads']
            case['affinity'] = [0, 2][:threads]
            chunks = (len(prompt) + 127) // 128
            case['operator_timings'] = dict(
                prefill=ComparisonTests.trace_phase(chunks, 1, chunks-1, 1),
                decode=ComparisonTests.trace_phase(count, count))
            key = f'{len(prompt)}-{threads}-{count}'
            capacity = len(prompt) + count + 8
            head = dict(isa='Avx2', kernel='tied_bf16_128', calls=1)
            cpu = VnniEvidenceTests.panels('Avx2', 'strict', 196 + (len(prompt)-1)//128 * 191, 196*count)
            cpu.update(requested_threads=threads, effective_threads=threads, tied_bf16_bytes=311164928,
                       tied_bf16_prefill=head, tied_bf16_decode=dict(head, calls=count))
            if len(prompt) == 26 and threads == 2:
                cpu['ggml_q4_prefill'].update(short_by_weight=137, short_by_column=54)
            cpu.update(gqa_dispatch('Avx2', len(prompt), 128, count, threads, kv_only=True))
            for name, samples in case['samples'].items():
                for i, row in enumerate(samples):
                    raw = dict(row, profile_decode_ms=(count - 1) * 1000 / row['profile_decode_tokens_per_sec'])
                    dest = directory / f'{name}-{key}-{i}'
                    if name == 'llama':
                        raw.update(threads=threads, prompt_tokens=prompt, requested_context=capacity)
                        dest.with_suffix('.json').write_text(json.dumps(raw))
                        continue
                    log = f"prompt_tokens={prompt}\ngenerated_tokens={raw.pop('tokens')}\n"
                    raw.update(cpu_execution=cpu, prefill_chunk_size=min(128, len(prompt)),
                               shared_lm_head_bytes=622329856, decode_tokens=count, kv_cache_dtype='f32',
                               max_sequence_length=capacity, kv_cache_bytes=229376 * (capacity-8),
                               kv_cache_capacity_bytes=229376 * capacity, kv_cache_allocated_bytes=229376 * capacity)
                    profile = dict(metrics=raw, artifact_sha256='model', cli_sha256='binary',
                                   artifact_digest_scope='whole_file')
                    dest.with_suffix('.log').write_text(log)
                    dest.with_suffix('.json').write_text(json.dumps(profile))
            cpu['operator_timings'] = case['operator_timings']
            (directory / f'trace-{key}.log').write_text(log)
            (directory / f'trace-{key}.json').write_text(json.dumps(profile))

    def test_raw_replay_checks_each_runtime_kv_and_separate_trace(self):
        from llama_compare import finalize
        report = self.matrix(dtype='q4_0')
        with TemporaryDirectory() as root:
            directory = Path(root)
            self.write_records(directory, report)
            finalize(report, directory)
            self.assertTrue(report['full_request_accepted'])
            for filename, field, value in [
                    ('llama-26-1-8-0', 'threads', 2),
                    ('llama-26-2-8-5', 'prompt_tokens', [1]),
                    ('llama-26-2-8-0', 'tokens', [True] * 8),
                    ('llama-256-2-8-3', 'ttft_ms', 99.),
                    ('llama-2048-2-128-4', 'requested_context', 128),
                    ('quantinfer-26-2-8-5', 'kv_cache_bytes', 0),
                    ('quantinfer-256-1-8-2', 'kv_cache_capacity_bytes', 1),
                    ('quantinfer-2048-2-128-0', 'kv_cache_allocated_bytes', 0),
                    ('quantinfer-26-1-8-2', 'profile_decode_ms', 10.),
                    ('quantinfer-26-1-8-3', 'cpu_execution.requested_threads', 2),
                    ('quantinfer-2048-2-8-3', 'decode_tokens', 7),
                    ('trace-2048-2-8', 'cpu_execution.operator_timings', {})]:
                path = directory / (filename + '.json')
                original = path.read_text()
                obj = json.loads(original)
                row = obj.get('metrics', obj)
                for key in field.split('.')[:-1]:
                    row = row[key]
                row[field.split('.')[-1]] = value
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError, msg=field):
                    finalize(report, directory)
                self.assertNotIn('accepted', report)
                path.write_text(original)
            for name in ('quantinfer-26-1-8-0', 'trace-26-1-8'):
                path = directory / (name + '.log')
                log = path.read_text()
                for key in ('prompt_tokens', 'generated_tokens'):
                    path.write_text(log.replace(key + '=[', key + '=[9, ', 1))
                    with self.assertRaises(ValueError):
                        finalize(report, directory)
                path.write_text(log)
            (directory / 'llama-2048-2-128-5.json').unlink()
            with self.assertRaises(FileNotFoundError):
                finalize(report, directory)
            self.assertNotIn('accepted', report)

    def test_total_latency_and_per_case_targets(self):
        from llama_compare import assess
        # Times are paired within each observation before taking the median.
        samples = {name: [dict(tokens=[1, 2], prefill_ms=t, ttft_ms=t,
                               profile_decode_tokens_per_sec=rate)
                          for t, rate in [(1, 1), (100, 10), (110, 12), (120, 11)]]
                   for name in ('llama', 'quantinfer')}
        result = summarize(samples, 0)
        self.assertEqual(result['llama']['request_ms'], 200)
        self.assertTrue(assess(result, 256, 'q4_0')['passed'])
        self.assertFalse(assess(result, 2048, 'q4_0')['passed'])
        self.assertTrue(assess(result, 2048, 'q4_k')['passed'])
        self.assertFalse(assess(dict(result, stable=False), 26, 'q4_0')['passed'])
        self.assertFalse(assess(dict(result, first_different_token=0), 26, 'q4_0')['passed'])
        with self.assertRaises(ValueError):
            summarize(samples, 0, pairs=5)
        samples['llama'][1]['ttft_ms'] = float('nan')
        with self.assertRaises(ValueError):
            summarize(samples, 0)


class VnniEvidenceTests(unittest.TestCase):
    @staticmethod
    def panels(isa, mode, prefill, decode):
        cpu = dict(effective_isa=isa)
        for phase, count in [('prefill', prefill), ('decode', decode)]:
            cpu[f'ggml_q4_{phase}'] = dict(isa=isa, output_channels=16,
                                           strict_calls=count if mode == 'strict' else 0,
                                           vnni_calls=count if mode == 'q8_vnni' else 0)
        return cpu

    def test_require_avx512_checks_the_reference_and_both_projection_phases(self):
        from llama_compare import verify_avx512_reference, verify_dispatch
        verify_avx512_reference('CPU : AVX2 = 1 | AVX512 = 1 | AVX512_VNNI = 1 |')
        for features in ('AVX512_VNNI = 1', 'AVX512 = 0', 'AVX2 = 1', 'NO_AVX512 = 1'):
            with self.assertRaises(ValueError):
                verify_avx512_reference(features)
        cpu = self.panels('Avx512', 'strict', 196, 1568)
        kernel = dict(dtype='Q4_0', layout='output_rows', isa='Avx512', kernel='q4_0_output_dot')
        cpu['matmul_dispatch'] = [kernel]
        verify_dispatch(cpu, 'q4_0', 'strict', 26, 8, require_avx512=True)
        for bad in (dict(effective_isa='Avx2'), dict(matmul_dispatch=[]),
                    dict(matmul_dispatch=[dict(kernel, isa='Avx2')]),
                    dict(ggml_q4_prefill=dict(cpu['ggml_q4_prefill'], isa='Avx2')),
                    dict(ggml_q4_decode=dict(cpu['ggml_q4_decode'], strict_calls=0))):
            with self.assertRaises(ValueError):
                verify_dispatch({**cpu, **bad}, 'q4_0', 'strict', 26, 8, require_avx512=True)

    def test_avx2_strict_cli_excludes_mixed_modes_and_unverified_other_types(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from llama_compare import parse_args
        fixed = ['--cli', 'cli', '--llama', 'probe', '--model', 'model', '--output', 'dir', '--avx2-only']
        self.assertEqual(parse_args(fixed).dtype, 'q4_0')
        for dtype in ('q4_k', 'q5_k', 'q6_k', 'f32'):
            self.assertEqual(parse_args(fixed + ['--dtype', dtype]).dtype, dtype)
        self.assertEqual(parse_args(fixed + ['--dtype', 'q4_k', '--integer-quality', 'q']).integer_quality,
                         Path('q'))
        self.assertEqual(parse_args(fixed + ['--dtype', 'f32', '--fused-quality', 'q']).fused_quality,
                         Path('q'))
        for args in (['--require-avx512'], ['--vnni-quality', 'q'], ['--require-amx'],
                     ['--dtype', 'q4_k', '--require-avx512'], ['--dtype', 'f32', '--require-avx512'],
                     ['--dtype', 'q8_0'],
                     ['--dtype', 'bf16', '--compact-prefill', 'bf16_dot', '--fused-quality', 'q']):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(fixed + args)

    def test_avx2_strict_checks_requested_isa_kernel_and_panels(self):
        from llama_compare import verify_dispatch
        cpu = self.panels('Avx2', 'strict', 196, 1568)
        kernel = dict(dtype='Q4_0', layout='output_rows', isa='Avx2', kernel='q4_0_output_dot')
        cpu.update(requested_isa='Avx2', matmul_dispatch=[kernel])
        verify_dispatch(cpu, 'q4_0', 'strict', 26, 8, require_avx2=True)
        for bad in (dict(requested_isa='Auto'), dict(effective_isa='Avx512'),
                    dict(matmul_dispatch=[]), dict(matmul_dispatch=[dict(kernel, isa='Avx512')]),
                    dict(matmul_dispatch=[dict(kernel, kernel='q4_0_q8_avx2')]),
                    dict(ggml_q4_prefill=dict(cpu['ggml_q4_prefill'], isa='Avx512')),
                    dict(ggml_q4_decode=dict(cpu['ggml_q4_decode'], strict_calls=0))):
            with self.assertRaises(ValueError):
                verify_dispatch({**cpu, **bad}, 'q4_0', 'strict', 26, 8, require_avx2=True)

    def test_short_q4_projections_exclude_single_worker_decode_and_full_chunks(self):
        from llama_compare import verify_dispatch
        for isa, enabled in [('Avx512', {5, 7, 8, 15}), ('Avx2', {8, 15, 16, 24, 26, 32})]:
            for tail in [0, 4, 5, 7, 8, 15, 16, 17, 23, 24, 26, 32, 33]:
                for workers in [1, 2]:
                    cpu = self.panels(isa, 'strict', 387 if tail else 196, 8 * 196)
                    cpu['effective_threads'] = workers
                    active = workers == 2 and tail in enabled
                    if active:
                        cpu['ggml_q4_prefill'].update(short_by_weight=137, short_by_column=54)
                    verify_dispatch(cpu, 'q4_0', 'strict', 128 + tail, 8)
                    for phase in ('ggml_q4_prefill', 'ggml_q4_decode'):
                        for key in ('short_by_weight', 'short_by_column'):
                            broken = dict(cpu[phase])
                            for count in (False, broken.get(key, 0) + 1):
                                broken[key] = count
                                with self.assertRaisesRegex(ValueError, 'short Q4_0'):
                                    verify_dispatch({**cpu, phase: broken}, 'q4_0', 'strict', 128 + tail, 8)
                            if active and phase == 'ggml_q4_prefill':
                                del broken[key]
                                with self.assertRaisesRegex(ValueError, 'short Q4_0'):
                                    verify_dispatch({**cpu, phase: broken}, 'q4_0', 'strict', 128 + tail, 8)

    def test_strict_cache_only_chunks_require_exact_coverage(self):
        from llama_compare import verify_dispatch, verify_attention
        from workload import gqa_dispatch
        for isa in ('Avx2', 'Avx512'):
            for tokens, calls in [(128, 196), (129, 387), (256, 387), (2048, 3061)]:
                cpu = self.panels(isa, 'strict', calls, 8 * 196)
                cpu.update(gqa_dispatch(isa, tokens, 128, 8, 1, kv_only=True))
                key = 'gqa_prefill_wide' if isa == 'Avx512' else 'gqa_prefill'
                self.assertEqual(cpu[key]['query_rows'], 27 * (tokens // 128) * 128)
                verify_dispatch(cpu, 'q4_0', 'strict', tokens, 8)
                verify_attention(cpu, tokens, 8, 1, online=False, kv_only=True)
                with self.assertRaises(ValueError):
                    verify_attention(cpu, tokens, 8, 1, online=False)
                if tokens > 128:
                    with self.assertRaises(ValueError):
                        verify_dispatch(cpu, 'q4_0', 'strict', tokens, 8, pre_kv_reference=True)
                for delta in [-5, -1, 1, 5]:
                    with self.assertRaises(ValueError):
                        verify_dispatch(self.panels(isa, 'strict', calls + delta, 8 * 196),
                                        'q4_0', 'strict', tokens, 8)

    def test_strict_avx2_k_requires_real_panel_rows_and_matching_kernel(self):
        from llama_compare import verify_dispatch
        for dtype, panel in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows'), ('q6_k', 'q6_panel_rows')]:
            kernel = dict(dtype=dtype.upper(), layout='output_rows', isa='Avx2', kernel='decoded_k_output_dot')
            if dtype == 'q6_k':
                kernel.update(layout='output_panels_16', kernel='q6_k_panel_6x16')
            for tokens, threads in [(26, 2), (256, 1), (129, 2), (141, 2), (141, 1)]:
                cpu = dict(requested_isa='Avx2', effective_isa='Avx2', effective_threads=threads,
                           matmul_dispatch=[kernel])
                if threads == 2:
                    cpu['decode_k_panel_row_groups'] = 8 * 56
                    cpu['prefill_k_panel_row_groups'] = {26: 1, 129: 56, 141: 1}[tokens]
                    cpu['k_column_splits_prefill'] = 0 if tokens == 129 else 191
                cpu[panel + '_prefill'] = tokens * 191 + 5
                cpu[panel + '_decode'] = 8 * 196
                if dtype != 'q6_k':
                    active = 128 if tokens == 129 else tokens
                    cpu['avx2_affine_rows_prefill'] = active * 191
                if dtype == 'q4_k':
                    cpu.update(paired_q4_k_gemv_prefill=196 if tokens == 129 else 5, paired_q4_k_gemv_decode=196 * 8)
                verify_dispatch(cpu, dtype, 'strict', tokens, 8, require_avx2=True)
                for phase in ('prefill', 'decode'):
                    key = 'paired_q4_k_gemv_' + phase
                    for count in ([0, cpu[key] - 1, cpu[key] + 1] if key in cpu else [1]):
                        with self.assertRaisesRegex(ValueError, 'paired Q4_K GEMV'):
                            verify_dispatch({**cpu, key: count}, dtype, 'strict', tokens, 8, require_avx2=True)
                for bad in (dict(requested_isa='Auto'), dict(effective_isa='Avx512'),
                            dict(matmul_dispatch=[]), dict(matmul_dispatch=[dict(kernel, kernel='k_q8_k_avx2')]),
                            dict(ordered_k_tile_rows_prefill=1), dict(ordered_k_tile_rows_decode=1),
                            {panel + '_prefill': (tokens - 1) * 196}, {panel + '_decode': 0}):
                    with self.subTest(dtype=dtype, bad=bad), self.assertRaises(ValueError):
                        verify_dispatch({**cpu, **bad}, dtype, 'strict', tokens, 8, require_avx2=True)

    def test_avx2_affine_reports_partial_workers_and_full_q5_token_tiles(self):
        from llama_compare import verify_dispatch
        for dtype, key in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows')]:
            for workers, tail, q4, q5 in [(1, 16, 16, 0), (2, 15, 15, 15), (2, 26, 26, 26),
                                          (2, 31, 31, 31), (2, 32, 32, 32), (2, 33, 33, 17)]:
                rows = 128 + (q4 if dtype == 'q4_k' else q5)
                cpu = dict(effective_isa='Avx2', effective_threads=workers, avx2_affine_rows_prefill=rows * 191,
                           k_column_splits_prefill=191 if tail in (15, 26, 31, 32) else 0,
                           prefill_k_panel_row_groups=1 if workers == 2 else 0)
                cpu['decode_k_panel_row_groups'] = 8 * 56 if workers == 2 else 0
                cpu[key + '_prefill'] = (128 + tail) * 191 + 5
                cpu[key + '_decode'] = 8 * 196
                if dtype == 'q4_k':
                    cpu.update(paired_q4_k_gemv_prefill=5, paired_q4_k_gemv_decode=196 * 8)
                verify_dispatch(cpu, dtype, 'strict', 128 + tail, 8)
                for change in (dict(avx2_affine_rows_prefill=0), dict(avx2_affine_rows_prefill=rows * 191 + 1),
                               dict(avx2_affine_rows_decode=1), dict(paired_k_rows_prefill=196)):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, **change}, dtype, 'strict', 128 + tail, 8)

    def test_strict_avx512_k_requires_each_resident_projection(self):
        from llama_compare import verify_dispatch, parse_args
        for dtype, key in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows'), ('q6_k', 'q6_panel_rows')]:
            args = parse_args(['--cli', 'cli', '--llama', 'probe', '--model', 'model', '--output', 'dir',
                               '--dtype', dtype, '--require-avx512'])
            self.assertTrue(args.require_avx512)
            kernel = dict(dtype=dtype.upper(), layout='output_rows', isa='Avx512', kernel='decoded_k_output_dot')
            if dtype == 'q6_k':
                kernel.update(layout='output_panels_16', kernel='q6_k_panel_tokens_16')
            cpu = dict(effective_isa='Avx512', effective_threads=2, matmul_dispatch=[kernel])
            cpu['paired_k_rows_prefill'] = 128 * 191
            cpu.update(prefill_k_panel_row_groups=56, decode_k_panel_row_groups=8 * 56)
            cpu[key + '_prefill'] = 128 * 191 + 196
            cpu[key + '_decode'] = 8 * 196
            if dtype != 'q6_k':
                cpu.update(quad_affine_gemv_prefill=196, quad_affine_gemv_decode=8 * 196)
            verify_dispatch(cpu, dtype, 'strict', 129, 8, require_avx512=True)
            for change in (dict(effective_isa='Avx2'), dict(ordered_k_tile_rows_prefill=1),
                           dict(paired_k_rows_prefill=129 * 196), dict(paired_k_rows_decode=1),
                           {key + '_decode': 0}, {key + '_prefill': 129 * 196},
                           {key + '_prefill': 128 * 191 + 195},
                           dict(matmul_dispatch=[dict(kernel, kernel='q6_k_panel_6x16')])):
                with self.subTest(dtype=dtype, change=change), self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, dtype, 'strict', 129, 8, require_avx512=True)

    def test_strict_k_groups_count_final_gate_up_and_single_row_tails(self):
        from llama_compare import verify_dispatch
        for threads, tail in [(1, 1), (2, 1), (2, 2), (2, 0)]:
            cpu = dict(effective_isa='Avx512', effective_threads=threads,
                       paired_k_rows_prefill=128 * 191,
                       q6_panel_rows_prefill=(128 + tail) * 191 + 5,
                       q6_panel_rows_decode=8 * 196, decode_k_panel_row_groups=8 * 56 if threads == 2 else 0,
                       prefill_k_panel_row_groups={0: 1, 1: 56, 2: 1}[tail] if threads == 2 else 0)
            verify_dispatch(cpu, 'q6_k', 'strict', 128 + tail, 8)
            for key in ('prefill_k_panel_row_groups', 'decode_k_panel_row_groups'):
                for wrong in [0, cpu[key] + 1]:
                    if wrong != cpu[key]:
                        with self.assertRaisesRegex(ValueError, 'strict K row groups'):
                            verify_dispatch({**cpu, key: wrong}, 'q6_k', 'strict', 128 + tail, 8)

    def test_strict_paired_k_accounts_for_each_partial_worker(self):
        from llama_compare import verify_dispatch
        for workers, tail, splits in [(1, 7, 0), (1, 8, 0), (2, 7, 0), (2, 8, 191),
                                      (2, 15, 191), (2, 16, 0), (2, 17, 191), (2, 23, 191),
                                      (2, 24, 0), (2, 25, 191), (2, 26, 191), (2, 32, 191),
                                      (2, 33, 0), (2, 0, 0)]:
            active = tail if tail >= 8 else 0
            cpu = dict(effective_isa='Avx512', effective_threads=workers,
                       k_column_splits_prefill=splits, paired_k_rows_prefill=(128 + active) * 191,
                       prefill_k_panel_row_groups=1 if workers == 2 else 0,
                       decode_k_panel_row_groups=8 * 56 if workers == 2 else 0,
                       q6_panel_rows_prefill=(128 + tail) * 191 + 5, q6_panel_rows_decode=8 * 196)
            verify_dispatch(cpu, 'q6_k', 'strict', 128 + tail, 8)
            for field in ('k_column_splits_prefill', 'k_column_splits_decode'):
                for invalid in (False, cpu.get(field, 0) + 1, 382):
                    with self.assertRaisesRegex(ValueError, 'strict K column splits'):
                        verify_dispatch({**cpu, field: invalid}, 'q6_k', 'strict', 128 + tail, 8)
            if splits:
                del cpu['k_column_splits_prefill']
                with self.assertRaisesRegex(ValueError, 'strict K column splits'):
                    verify_dispatch(cpu, 'q6_k', 'strict', 128 + tail, 8)
                cpu['k_column_splits_prefill'] = splits
            for change in (dict(paired_k_rows_prefill=0), dict(effective_threads=3),
                           dict(effective_isa='Avx2'), dict(paired_k_rows_decode=1)):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, 'q6_k', 'strict', 128 + tail, 8)

    def test_avx2_q4_requires_exclusive_kernel_and_panels(self):
        from llama_compare import verify_dispatch
        for isa in ('Avx2', 'Avx512'):
            cpu = self.panels(isa, 'q8_avx2', 196, 1568)
            kernel = dict(dtype='Q4_0', layout='output_rows', isa='Avx2', kernel='q4_0_q8_avx2')
            cpu['matmul_dispatch'] = [kernel]
            for phase, count in [('prefill', 196), ('decode', 1568)]:
                cpu[f'ggml_q4_{phase}'].update(isa='Avx2', avx2_calls=count)
            verify_dispatch(cpu, 'q4_0', 'q8_avx2', 26, 8)
            for mode in ('strict', 'q8_vnni', 'integer'):
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, 'q4_0', mode, 26, 8)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, 'q4_0', 'q8_avx2', 26, 8, require_amx=True)
            for dispatch in ([], [dict(kernel, kernel='q4_0_q8_vnni')], [dict(kernel, isa='Avx512')]):
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(cpu, matmul_dispatch=dispatch), 'q4_0', 'q8_avx2', 26, 8)
            for key in ('ggml_q4_prefill', 'ggml_q4_decode'):
                for change in (dict(isa='Avx512'), dict(avx2_calls=195), dict(strict_calls=1), dict(vnni_calls=1)):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, key: {**cpu[key], **change}}, 'q4_0', 'q8_avx2', 26, 8)
                for mode in ('strict', 'q8_vnni'):
                    mixed = self.panels(isa, mode, 196, 1568)
                    mixed[key]['avx2_calls'] = 1
                    with self.assertRaises(ValueError):
                        verify_dispatch(mixed, 'q4_0', mode, 26, 8)

    def test_grouped_f32_decode_window_counts_only_eligible_steps(self):
        from workload import grouped_gqa_rows
        for workers in (1, 2):
            for length, expected in [(1019, 0), (1020, 1), (1023, 4), (4094, 4),
                                     (8192, 4), (32766, 2), (32768, 0)]:
                self.assertEqual(grouped_gqa_rows(length, 4, workers), expected * 28)
        self.assertEqual(grouped_gqa_rows(2048, 4, 3), 0)

    def test_requires_complete_panel_coverage_in_both_phases(self):
        from llama_compare import verify_dispatch
        for mode in ('strict', 'q8_vnni'):
            for isa in ('Avx512', 'Avx2'):
                cpu = self.panels(isa, mode, 3061 if mode == 'strict' else 3136, 25088)
                with self.assertRaisesRegex(ValueError, 'grouped F32'):
                    verify_dispatch(cpu, 'q4_0', mode, 2048, 128)
                cpu['grouped_gqa_rows'] = 28 * 128
                verify_dispatch(cpu, 'q4_0', mode, 2048, 128)
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, 'q4_0', mode, 2049, 128)
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, 'q4_0', mode, 2048, 127)
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, 'f32', mode, 2048, 128)
                for phase in ('prefill', 'decode'):
                    key = f'ggml_q4_{phase}'
                    missing = cpu.copy()
                    del missing[key]
                    with self.assertRaises(ValueError):
                        verify_dispatch(missing, 'q4_0', mode, 2048, 128)
                    for change in [dict(isa='Scalar'), dict(output_channels=8),
                                   dict(vnni_calls=1), dict(strict_calls=1)]:
                        altered = {**cpu, key: {**cpu[key], **change}}
                        with self.assertRaises(ValueError):
                            verify_dispatch(altered, 'q4_0', mode, 2048, 128)

    def test_amx_stripes_and_vnni_tail_checked_separately(self):
        from llama_compare import verify_dispatch
        for length, stripes, tail_calls in [(26, 0, 196), (32, 392, 0), (144, 1764, 0),
                                            (154, 1568, 196), (2048, 25088, 0)]:
            cpu = self.panels('Avx512', 'q8_vnni', tail_calls, 1568)
            if length == 2048:
                cpu['grouped_gqa_rows'] = 28 * 8
            if not tail_calls:
                del cpu['ggml_q4_prefill']
            if stripes:
                cpu['amx_prefill'] = dict(kernel='amx_int8_q4_0_q8_16x16x32', panels=stripes)
                with self.assertRaises(ValueError):
                    verify_dispatch(cpu, 'q4_0', 'q8_vnni', length, 8)
            verify_dispatch(cpu, 'q4_0', 'q8_vnni', length, 8, require_amx=True)
            for change in (dict(amx_prefill=dict(kernel='amx_int8_q4_0_q8_16x16x32', panels=stripes+1)),
                           dict(amx_prefill=dict(kernel='unknown', panels=stripes)),
                           dict(ggml_q4_prefill=dict(isa='Avx512', output_channels=16,
                                                     strict_calls=0, vnni_calls=tail_calls+196)),
                           dict(ggml_q4_decode={}), dict(amx_decode={})):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, 'q4_0', 'q8_vnni', length, 8, require_amx=True)
        with self.assertRaises(ValueError):
            verify_dispatch(self.panels('Avx512', 'strict', 196, 196), 'q4_0', 'strict', 26, 1,
                            require_amx=True)

    def test_ordered_f32_final_gemv_depends_on_tail_width(self):
        from llama_compare import verify_dispatch
        for n, panels, tiles, gemv in [(1, 196, 0, 196), (7, 196, 0, 5), (8, 196, 191, 5),
                                       (128, 196, 191, 5), (129, 387, 191, 196), (135, 387, 191, 5),
                                       (136, 387, 382, 5), (257, 578, 382, 196)]:
            cpu = dict(effective_isa='Avx512', effective_threads=2, prefill_f32_panel_calls=panels,
                       prefill_float_tile_calls=tiles, prefill_row_gemv_calls=gemv,
                       decode_row_gemv_calls=196, decode_f32_panel_calls=196)
            verify_dispatch(cpu, 'f32', 'strict', n, 1)
            for key in ('prefill_f32_panel_calls', 'prefill_float_tile_calls', 'prefill_row_gemv_calls'):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, key: cpu[key] + 1}, 'f32', 'strict', n, 1)

    def test_float_tiles_cover_every_prefill_chunk_and_skip_decode(self):
        from llama_compare import verify_dispatch
        for isa in ('Avx2', 'Avx512'):
            cpu = dict(effective_isa=isa, effective_threads=1, grouped_gqa_rows=3584,
                       prefill_float_tile_calls=3056, prefill_row_gemv_calls=5, decode_row_gemv_calls=25088,
                       prefill_f32_panel_calls=3061, decode_f32_panel_calls=25088)
            verify_dispatch(cpu, 'f32', 'strict', 2048, 128)
            for change in [dict(effective_isa='Scalar'), dict(prefill_float_tile_calls=0),
                           dict(prefill_float_tile_calls=3135), dict(decode_float_tile_calls=1),
                           dict(prefill_row_gemv_calls=1), dict(decode_row_gemv_calls=25087)]:
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, 'f32', 'strict', 2048, 128)

    def test_strict_avx2_f32_requires_matching_layout_and_no_fusion(self):
        from llama_compare import verify_dispatch
        head = dict(dtype='F32', layout='output_rows', isa='Scalar', kernel='f32_output_dot')
        row = dict(dtype='F32', layout='row_major', isa='Avx2', kernel='f32_scaled_add')
        panel = dict(dtype='F32', layout='output_panels_16', isa='Avx2', kernel='f32_panel_6x16')
        for threads in (1, 2):
            cpu = dict(requested_isa='Avx2', effective_isa='Avx2', effective_threads=threads,
                       matmul_dispatch=[panel, head], prefill_float_tile_calls=382,
                       prefill_row_gemv_calls=5, decode_row_gemv_calls=1568)
            cpu.update(prefill_f32_panel_calls=387, decode_f32_panel_calls=1568)
            verify_dispatch(cpu, 'f32', 'strict', 256, 8, require_avx2=True)
            for change in (dict(matmul_dispatch=[row, head]), dict(matmul_dispatch=[panel, row]),
                           dict(matmul_dispatch=[head]), dict(prefill_fused_float_calls=392),
                           dict(prefill_f32_panel_calls=391), dict(decode_f32_panel_calls=1),
                           dict(effective_threads=3)):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, 'f32', 'strict', 256, 8, require_avx2=True)

    def test_strict_avx512_f32_requires_dual_panels_and_complete_ordered_coverage(self):
        from llama_compare import parse_args, verify_dispatch
        args = parse_args(['--cli', 'cli', '--llama', 'probe', '--model', 'model', '--output', 'dir',
                           '--dtype', 'f32', '--require-avx512'])
        self.assertTrue(args.require_avx512)
        head = dict(dtype='F32', layout='output_rows', isa='Scalar', kernel='f32_output_dot')
        panel = dict(dtype='F32', layout='output_panels_16', isa='Avx512', kernel='f32_panel_13x32')
        for threads in (1, 2):
            cpu = dict(effective_isa='Avx512', effective_threads=threads, matmul_dispatch=[panel, head],
                       prefill_float_tile_calls=382, prefill_row_gemv_calls=5, decode_row_gemv_calls=1568,
                       prefill_f32_panel_calls=387, decode_f32_panel_calls=1568)
            verify_dispatch(cpu, 'f32', 'strict', 256, 8, require_avx512=True)
            for change in (dict(matmul_dispatch=[dict(panel, kernel='f32_panel_6x16'), head]),
                           dict(matmul_dispatch=[head]), dict(prefill_fused_float_calls=392),
                           dict(effective_isa='Avx2'), dict(effective_threads=3),
                           dict(prefill_f32_panel_calls=391), dict(decode_f32_panel_calls=0)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **change}, 'f32', 'strict', 256, 8, require_avx512=True)
            fused = dict(cpu, prefill_fused_float_calls=392, prefill_float_tile_calls=392,
                         prefill_row_gemv_calls=0, prefill_f32_panel_calls=392)
            verify_dispatch(fused, 'f32', 'fused', 256, 8)
            del cpu['decode_f32_panel_calls'], fused['prefill_f32_panel_calls']
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, 'f32', 'strict', 256, 8, require_avx512=True)
            with self.assertRaises(ValueError):
                verify_dispatch(fused, 'f32', 'fused', 256, 8)

    def test_avx2_fma_requires_all_resident_projection_calls_on_both_worker_counts(self):
        from llama_compare import verify_dispatch
        for prompt, tiles, gemv in [(26, 196, 0), (129, 196, 196), (131, 196, 0), (256, 392, 0)]:
            panels = ((prompt + 127) // 128) * 196
            cpu = dict(requested_isa='Avx2', effective_isa='Avx2', effective_threads=2,
                       prefill_float_tile_calls=tiles, prefill_fused_float_calls=tiles,
                       prefill_row_gemv_calls=gemv, decode_row_gemv_calls=1568,
                       prefill_f32_panel_calls=panels, decode_f32_panel_calls=1568)
            verify_dispatch(cpu, 'f32', 'fused', prompt, 8, require_avx2=True)
            for bad in (dict(prefill_f32_panel_calls=panels - 1), dict(decode_f32_panel_calls=0),
                        dict(effective_threads=3), dict(prefill_float_tile_calls=tiles + 1)):
                with self.assertRaises(ValueError):
                    verify_dispatch({**cpu, **bad}, 'f32', 'fused', prompt, 8, require_avx2=True)
            single = dict(cpu, effective_threads=1)
            verify_dispatch(single, 'f32', 'fused', prompt, 8, require_avx2=True)
            del single['prefill_f32_panel_calls'], single['decode_f32_panel_calls']
            with self.assertRaises(ValueError):
                verify_dispatch(single, 'f32', 'fused', prompt, 8, require_avx2=True)

    def test_online_must_match_completed_tiles_and_quality_mode(self):
        from llama_compare import verify_dispatch
        cpu = self.panels('Avx512', 'q8_vnni', 196, 1568)
        rows = 24 * 28
        hit = dict(kernel='gqa_online_8x2', isa='Avx512', query_rows=rows)
        verify_dispatch(dict(cpu, gqa_online=hit), 'q4_0', 'q8_vnni', 26, 8, online=True)
        for counters in [{}, dict(gqa_online=dict(hit, query_rows=rows-8)),
                         dict(gqa_online=dict(hit, isa='Avx2')),
                         dict(gqa_online=hit, gqa_prefill={'query_rows': 4})]:
            with self.assertRaises(ValueError):
                verify_dispatch({**cpu, **counters}, 'q4_0', 'q8_vnni', 26, 8, online=True)
        with self.assertRaises(ValueError):
            verify_dispatch(dict(cpu, gqa_online=hit), 'q4_0', 'q8_vnni', 26, 8)

    def test_requires_same_revision_model_and_calibration(self):
        import json
        import tempfile
        from llama_compare import verified_vnni
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for variant, name in [('q4_ggml', 'control.json'), ('q4_vnni', 'task-quality.json')]:
                report = dict(q4_report(variant), source_commit='abc', artifact_sha256='sha')
                (root / name).write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verified_vnni(root, 'abc', 'sha', 'q4_0')
            (root / 'imatrix.sha256').write_text('d' * 64 + '  imatrix.json\n')
            evidence = verified_vnni(root, 'abc', 'sha', 'q4_0')
            self.assertEqual(evidence['mode'], 'q8_vnni')
            self.assertEqual(evidence['imatrix_sha256'], 'd' * 64)
            for args in [('xyz', 'sha', 'q4_0'), ('abc', 'wrong', 'q4_0'), ('abc', 'sha', 'q4_k')]:
                with self.assertRaises(ValueError):
                    verified_vnni(root, *args)
            for malformed in ('', 'd' * 64, 'z' * 64 + '  imatrix.json', 'd' * 64 + '  wrong.json',
                              'd' * 64 + '  imatrix.json\nextra', 'a  imatrix.json'):
                (root / 'imatrix.sha256').write_text(malformed)
                with self.subTest(identity=malformed), self.assertRaises(ValueError):
                    verified_vnni(root, 'abc', 'sha', 'q4_0')


class IntegerEvidenceTests(unittest.TestCase):
    def test_integer_counts_are_per_phase_and_per_format(self):
        from llama_compare import INTEGER_DTYPES, verify_dispatch

        for dtype in INTEGER_DTYPES:
            cpu = {f'integer_{phase}': {dtype: 196} for phase in ('prefill', 'decode')}
            if dtype.endswith('_k'):
                cpu.update(effective_isa='Avx2', k_panel_rows_prefill=26*196,
                           k_input_batches_prefill=112, k_input_batches_decode=112, matmul_dispatch=[
                    dict(dtype=dtype.upper(), layout='output_rows', isa='Avx2', kernel='k_q8_k_avx2')])
            else:
                panel = dict(isa='Avx2', output_channels=16, avx2_calls=196, vnni_calls=0)
                cpu.update(effective_isa='Avx2', ggml_q8_prefill=panel, ggml_q8_decode=panel)
            verify_dispatch(cpu, dtype, 'integer', 26, 1)
            hit = dict(kernel='gqa_online_4x2', isa='Avx2', query_rows=24*28)
            verify_dispatch(dict(cpu, gqa_online=hit), dtype, 'integer', 26, 1, online=True)
            for wrong in [dict(hit, kernel='gqa_online_8x2'), dict(hit, isa='Avx512'),
                          dict(hit, query_rows=26*28), {}]:
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(cpu, gqa_online=wrong), dtype, 'integer', 26, 1, online=True)
            with self.assertRaises(ValueError):
                verify_dispatch(dict(cpu, gqa_online=hit), dtype, 'integer', 26, 1)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, dtype, 'strict', 26, 1)
            with self.assertRaises(ValueError):
                verify_dispatch(cpu, dtype, 'q8_vnni', 26, 1)
            for phase in ('prefill', 'decode'):
                for counts in ({}, {dtype: 0}, {dtype: 195}, {dtype: 197}, {dtype: 196, 'other': 1}, {'q8_0' if dtype != 'q8_0' else 'q6_k': 1}):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, f'integer_{phase}': counts}, dtype, 'integer', 26, 1)

    def test_k_integer_dispatch_requires_an_exact_kernel_under_the_isa_ceiling(self):
        from llama_compare import verify_dispatch

        for dtype in ('q4_k', 'q5_k', 'q6_k'):
            cpu = dict(effective_isa='Avx512', integer_prefill={dtype: 196}, integer_decode={dtype: 196},
                       k_input_batches_prefill=112, k_input_batches_decode=112)
            wide = dict(dtype=dtype.upper(), layout='output_rows', isa='Avx512', kernel='k_q8_k_avx512_vnni')
            fallback = dict(wide, isa='Avx2', kernel='k_q8_k_avx2')
            verify_dispatch(dict(cpu, matmul_dispatch=[fallback], k_panel_rows_prefill=26*196),
                            dtype, 'integer', 26, 1)
            for n, threads, covered in [(23, 2, 0), (24, 1, 24), (26, 1, 26), (26, 2, 26),
                                        (31, 2, 31), (32, 1, 32), (32, 2, 32), (33, 1, 0),
                                        (64, 2, 64), (128, 2, 128), (154, 1, 154), (2048, 2, 2048)]:
                steps = (n + 127) // 128
                data = dict(cpu, effective_threads=threads, matmul_dispatch=[wide],
                            integer_prefill={dtype: 196 * steps}, k_input_batches_prefill=112 * steps,
                            k_panel_rows_prefill=196 * covered)
                if n == 2048:
                    data['grouped_gqa_rows'] = 28
                verify_dispatch(data, dtype, 'integer', n, 1)
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(data, k_panel_rows_decode=196), dtype, 'integer', n, 1)
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(data, k_panel_rows_prefill=196 * covered + 1), dtype, 'integer', n, 1)
                narrow = dict(data, matmul_dispatch=[fallback],
                              k_panel_rows_prefill=covered * 196)
                verify_dispatch(narrow, dtype, 'integer', n, 1)
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(narrow, k_panel_rows_prefill=narrow['k_panel_rows_prefill']+1),
                                    dtype, 'integer', n, 1)
                if covered:
                    for selected in [data, narrow]:
                        with self.assertRaises(ValueError):
                            verify_dispatch(dict(selected, k_panel_rows_prefill=0), dtype, 'integer', n, 1)
            for phase in ('prefill', 'decode'):
                for count in (0, 111, 113, 196):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, 'matmul_dispatch': [wide], f'k_input_batches_{phase}': count},
                                        dtype, 'integer', 26, 1)
            for entries in ([], [wide, fallback], [dict(wide, isa='Avx2')], [dict(wide, dtype='F32')],
                            [dict(wide, kernel='k_output_dot')], [dict(wide, layout='row_major')]):
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(cpu, matmul_dispatch=entries), dtype, 'integer', 26, 1)
            with self.assertRaises(ValueError):
                verify_dispatch(dict(cpu, effective_isa='Avx2', matmul_dispatch=[wide]), dtype, 'integer', 26, 1)

    def test_w8_panel_counts_cover_both_phases_on_the_selected_kernel(self):
        from llama_compare import verify_dispatch

        base = dict(effective_isa='Avx2', integer_prefill={'q8_0': 196}, integer_decode={'q8_0': 1568})
        with self.assertRaises(ValueError):
            verify_dispatch(base, 'q8_0', 'integer', 26, 8)
        for isa, active in (('Avx2', 'Avx2'), ('Avx512', 'Avx2'), ('Avx512', 'Avx512')):
            def panel(n):
                return dict(isa=active, output_channels=16, avx2_calls=n if active == 'Avx2' else 0,
                            vnni_calls=n if active == 'Avx512' else 0)
            cpu = dict(base, effective_isa=isa, ggml_q8_prefill=panel(196), ggml_q8_decode=panel(1568))
            verify_dispatch(cpu, 'q8_0', 'integer', 26, 8)
            if active == 'Avx512':
                with self.assertRaises(ValueError):
                    verify_dispatch(dict(cpu, effective_isa='Avx2'), 'q8_0', 'integer', 26, 8)
            for key in ('ggml_q8_prefill', 'ggml_q8_decode'):
                missing = cpu.copy()
                del missing[key]
                with self.assertRaises(ValueError):
                    verify_dispatch(missing, 'q8_0', 'integer', 26, 8)
                for change in (dict(avx2_calls=1), dict(vnni_calls=1), dict(isa='mixed'), dict(output_channels=8)):
                    with self.assertRaises(ValueError):
                        verify_dispatch({**cpu, key: dict(cpu[key], **change)}, 'q8_0', 'integer', 26, 8)

    def test_no_reuse_across_files_commits_or_formats(self):
        import json
        import tempfile
        from llama_compare import INTEGER_DTYPES, verified_integer

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            common = dict(status='passed', quality_status='passed', failures=[],
                          source_commit='abc', artifact_sha256='sha', artifact_verification_complete=True,
                          reference_sha256='ref', test_executable_sha256='exe', inventory={'w': 196},
                          baseline={'correct': 22}, protocol={'version': 1}, effective_isa='Avx2',
                          effective_threads=1, perplexity_ratio=1.14,
                          actual={'correct': 23, 'token_normalized_correct': 22})
            for dtype in INTEGER_DTYPES:
                for mode, name in [('ggml', 'control.json'), ('integer', 'task-quality.json')]:
                    variant = f'{dtype}_{mode}'
                    (root / name).write_text(json.dumps(dict(common, variant=variant,
                                                             intermediate_chunk=chunk_record(variant, 'Avx2'))))
                evidence = verified_integer(root, 'abc', 'sha', dtype)
                self.assertEqual(evidence['mode'], 'integer')
                self.assertFalse(evidence['online_attention'])
                candidate = dict(common, variant=f'{dtype}_integer', online_attention=True,
                                 online_query_rows=1024*28,
                                 actual=dict(common['actual'], predicted_perplexity_tokens=1024))
                (root / 'task-quality.json').write_text(json.dumps(candidate))
                self.assertTrue(verified_integer(root, 'abc', 'sha', dtype)['online_attention'])
                imatrix = root / 'imatrix.sha256'
                imatrix.write_text('a' * 64 + '  imatrix.json\n')
                if dtype in ('q4_k', 'q5_k'):
                    self.assertEqual(verified_integer(root, 'abc', 'sha', dtype)['imatrix_sha256'], 'a'*64)
                    imatrix.write_text('malformed')
                with self.assertRaises(ValueError):
                    verified_integer(root, 'abc', 'sha', dtype)
                imatrix.unlink()
                wrong = 'q5_k' if dtype != 'q5_k' else 'q8_0'
                for args in [('xyz', 'sha', dtype), ('abc', 'other', dtype), ('abc', 'sha', wrong),
                             ('abc', 'sha', 'q4_0'), ('abc', 'sha', 'f32')]:
                    with self.assertRaises(ValueError):
                        verified_integer(root, *args)
                (root / 'control.json').write_text(json.dumps(dict(common, variant=f'{dtype}_ggml',
                                                                    status='failed')))
                with self.assertRaises(ValueError):
                    verified_integer(root, 'abc', 'sha', dtype)
