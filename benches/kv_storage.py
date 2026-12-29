"""Compare fixed, complete F32 and compact KV process samples without dropping outliers."""
import math
import statistics

from workload import gqa_dispatch

TIMINGS = ('model_load_ms', 'prefill_ms', 'ttft_ms', 'profile_decode_ms')
THROUGHPUT = 'profile_decode_tokens_per_sec'


def check_isa(cpu, cpu_isa):
    """Validate each process, including warm-up and the independent EOS check."""
    if cpu_isa is None:
        return
    expected = {'avx2': 'Avx2', 'avx512': 'Avx512'}.get(cpu_isa)
    if (not expected or not isinstance(cpu, dict) or
            cpu.get('requested_isa') != expected or cpu.get('effective_isa') != expected):
        raise ValueError('KV process did not use the requested CPU ISA')
    # The ordered F32 output-row dot is scalar. Short AVX-512 prompts
    # can finish with a four-query AVX2 tile or use only narrow tiles.
    dispatch = cpu.get('matmul_dispatch')
    if (not isinstance(dispatch, list) or not dispatch
            or any(not isinstance(row, dict) or row.get('isa') not in ('Scalar', expected)
                   for row in dispatch)
            or not any(row.get('isa') == expected and row.get('layout') == 'row_major'
                       and row.get('dtype') == 'F32' for row in dispatch)):
        raise ValueError('KV matrix dispatch differs from the requested CPU ISA')
    for field in ('tied_bf16_prefill', 'tied_bf16_decode', 'gqa_decode'):
        if not isinstance(cpu.get(field), dict) or cpu[field].get('isa') != expected:
            raise ValueError(f'wrong KV {field} ISA')
    tiles = {'gqa_prefill': 'Avx2', 'gqa_prefill_wide': 'Avx512'}
    if not cpu.keys() & tiles.keys():
        raise ValueError('missing KV prefill dispatch')
    for field in cpu.keys() & tiles.keys():
        if (not isinstance(cpu[field], dict) or cpu[field].get('isa') != tiles[field]
                or (field == 'gqa_prefill_wide' and expected != 'Avx512')):
            raise ValueError('wrong KV prefill ISA')


def compare(rows, protocol, *, cpu_isa=None):
    kinds = protocol['kv_storage']
    if kinds not in (['f32', 'f16'], ['f32', 'q8_0']):
        raise ValueError('expected a supported F32/compact storage pair')
    compact = kinds[1]
    numerator, denominator = (9, 32) if compact == 'q8_0' else (1, 2)
    paired = protocol['paired_measurements']
    memory = protocol['memory']
    if memory[f'{compact}_kv_capacity_fraction'] != numerator / denominator:
        raise ValueError('wrong physical KV ratio for this storage type')
    failures, ratios = [], {}
    expected_count = paired['measured_alternating_pairs']
    if set(rows) != set(kinds) or any(len(rows[k]) != expected_count for k in rows):
        raise ValueError(f'complete F32/{compact} measured pairs are required')
    execution = rows['f32'][0]['metrics']['cpu_execution']
    if (not isinstance(execution, dict) or execution.get('requested_threads') != paired['threads']
            or execution.get('effective_threads') != paired['threads'] or not execution.get('matmul_dispatch')):
        raise ValueError('missing actual CPU execution information')
    # Dedicated score buffers leave all complete query tiles available.
    # Derive both sides from the workload, never trust the observed counts.
    common = {k: v for k, v in execution.items() if k not in
              ('gqa_prefill', 'gqa_prefill_wide', 'gqa_decode', 'grouped_gqa_rows', 'gqa_online')}
    expected = {kind: dict(common) for kind in rows}
    if execution.get('effective_isa') in ('Avx2', 'Avx512'):
        chunk = protocol['prefill_chunk_tokens']
        length = protocol['long_prompt_tokens']
        for kind, dispatch in expected.items():
            dispatch.update(gqa_dispatch(execution['effective_isa'], length, chunk, paired['decode_tokens'],
                                         paired['threads'], storage=kind))
    for dtype, samples in rows.items():
        tokens = samples[0]['tokens']
        for sample in samples:
            m = sample['metrics']
            check_isa(m['cpu_execution'], cpu_isa)
            if m['workspace_allocated_bytes'] < 0:
                raise ValueError('invalid workspace accounting')
            wide = 'gqa_prefill_wide' in expected[dtype]
            if dtype == compact and (wide or cpu_isa == 'avx2'):
                # Only one score span per worker, even when multiple query
                # tiles share KV via the unwritten output suffix.
                lanes = 16 if wide else 8
                limit = protocol['long_prompt_tokens'] * lanes * 4 * min(2, paired['threads'])
                retained = m.get('prefill_workspace_allocated_bytes')
                if type(retained) is not int or not 0 < retained <= limit:
                    width = 'wide' if wide else 'AVX2'
                    raise ValueError(f'invalid {width} {dtype.upper()} prefill workspace')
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
    for a, b in zip(rows['f32'], rows[compact]):
        a, b = a['metrics'], b['metrics']
        for metric in ('kv_cache_bytes', 'kv_cache_allocated_bytes', 'kv_cache_capacity_bytes'):
            if a[metric] <= 0 or b[metric] * denominator != a[metric] * numerator:
                failures.append(f'wrong physical {compact} size for {metric}')
        fraction = ((b['kv_cache_allocated_bytes'] + b['workspace_allocated_bytes'])
                    / (a['kv_cache_allocated_bytes'] + a['workspace_allocated_bytes']))
        if fraction > memory[f'maximum_{compact}_kv_and_workspace_fraction_of_f32']:
            failures.append('KV plus decode workspace exceeds the frozen fraction')
    for metric in (*TIMINGS, THROUGHPUT, 'peak_rss_kib', 'resident_rss_kib'):
        med = {kind: statistics.median(s['metrics'][metric] for s in samples) for kind, samples in rows.items()}
        ratio = med[compact] / med['f32']
        ratios[metric] = ratio
        limit = (paired['minimum_throughput_ratio'] if metric == THROUGHPUT else
                 memory[f'maximum_{compact}_peak_rss_ratio'] if metric == 'peak_rss_kib' else
                 memory[f'maximum_{compact}_resident_rss_ratio'] if metric == 'resident_rss_kib' else
                 paired['maximum_latency_ratio'])
        if (ratio < limit if metric == THROUGHPUT else ratio > limit):
            failures.append(f'{metric}: ratio {ratio} violates {limit}')
    return {'passed': not failures, 'ratios': ratios, 'failures': failures}
