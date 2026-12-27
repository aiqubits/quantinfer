"""Compare fixed, complete F32/F16 KV process samples without dropping outliers."""
import math
import statistics

TIMINGS = ('model_load_ms', 'prefill_ms', 'ttft_ms', 'profile_decode_ms')
THROUGHPUT = 'profile_decode_tokens_per_sec'


def compare(rows, protocol):
    paired = protocol['paired_measurements']
    memory = protocol['memory']
    failures, ratios = [], {}
    expected_count = paired['measured_alternating_pairs']
    if set(rows) != {'f32', 'f16'} or any(len(rows[k]) != expected_count for k in rows):
        raise ValueError('complete F32/F16 measured pairs are required')
    execution = rows['f32'][0]['metrics']['cpu_execution']
    if (not isinstance(execution, dict) or execution.get('requested_threads') != paired['threads']
            or execution.get('effective_threads') != paired['threads'] or not execution.get('matmul_dispatch')):
        raise ValueError('missing actual CPU execution information')
    # The F16 kernel streams half tiles and uses separate score storage.
    # Keep all other dispatch metadata identical, including decode and ISA.
    expected = {kind: dict(execution) for kind in rows}
    if execution.get('effective_isa') in ('Avx2', 'Avx512'):
        chunk = protocol['prefill_chunk_tokens']
        length = protocol['long_prompt_tokens']
        counts = {'f32': 0, 'f16': 0}
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            counts['f16'] += (end - start) // 4 * 4
            if end > 256:
                spare = math.ceil(end / 256) if end <= 2048 else 0
                counts['f32'] += max(0, end - start - spare) // 4 * 4
        for kind, count in counts.items():
            expected[kind]['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=count * 28)
            calls = paired['decode_tokens'] * 28
            expected[kind]['gqa_decode'] = dict(kernel='gqa_1x2', isa=execution['effective_isa'],
                                                 calls=calls, query_rows=calls)
    for dtype, samples in rows.items():
        tokens = samples[0]['tokens']
        for sample in samples:
            m = sample['metrics']
            if m['workspace_allocated_bytes'] < 0:
                raise ValueError('invalid workspace accounting')
            if (m['kv_cache_dtype'] != dtype or m['cpu_execution'] != expected[dtype]
                    or sample['tokens'] != tokens or len(tokens) != paired['decode_tokens']
                    or m['max_sequence_length'] != protocol['long_prompt_tokens'] + paired['decode_tokens']
                    or m['prefill_chunk_size'] != protocol['prefill_chunk_tokens']):
                raise ValueError('mismatched execution, KV dtype, tokens or workload')
        for metric in (*TIMINGS, THROUGHPUT, 'peak_rss_kib', 'resident_rss_kib'):
            values = [s['metrics'][metric] for s in samples]
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f'invalid {dtype}/{metric}')
            if metric in (*TIMINGS, THROUGHPUT) and max(values) / min(values) > paired['maximum_timing_spread']:
                failures.append(f'{dtype}: unstable {metric}')
    for a, b in zip(rows['f32'], rows['f16']):
        a, b = a['metrics'], b['metrics']
        for metric in ('kv_cache_bytes', 'kv_cache_allocated_bytes', 'kv_cache_capacity_bytes'):
            if a[metric] <= 0 or b[metric] * 2 != a[metric]:
                failures.append(f'physical KV size is not half: {metric}')
        fraction = ((b['kv_cache_allocated_bytes'] + b['workspace_allocated_bytes'])
                    / (a['kv_cache_allocated_bytes'] + a['workspace_allocated_bytes']))
        if fraction > memory['maximum_f16_kv_and_workspace_fraction_of_f32']:
            failures.append('KV plus decode workspace exceeds the frozen fraction')
    for metric in (*TIMINGS, THROUGHPUT, 'peak_rss_kib', 'resident_rss_kib'):
        med = {kind: statistics.median(s['metrics'][metric] for s in samples) for kind, samples in rows.items()}
        ratio = med['f16'] / med['f32']
        ratios[metric] = ratio
        limit = (paired['minimum_throughput_ratio'] if metric == THROUGHPUT else
                 memory['maximum_f16_peak_rss_ratio'] if metric == 'peak_rss_kib' else
                 memory['maximum_f16_resident_rss_ratio'] if metric == 'resident_rss_kib' else
                 paired['maximum_latency_ratio'])
        if (ratio < limit if metric == THROUGHPUT else ratio > limit):
            failures.append(f'{metric}: ratio {ratio} violates {limit}')
    return {'passed': not failures, 'ratios': ratios, 'failures': failures}
