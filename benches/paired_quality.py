"""Validate two complete public quality reports for the same GGML weights."""
import json
import math
import os
import re
import sys
from pathlib import Path

from quality_replay import replay


INTEGER_DTYPES = ('q4_k', 'q5_k', 'q6_k', 'q8_0')


def qualified_integer_formats(jobs, revision):
    """Select completed pairs only. Each benchmark rechecks the actual reports."""
    if not revision or jobs['total_count'] != len(jobs['jobs']):
        raise ValueError('incomplete quality job inventory')
    expected = {f'quality ({dtype}_integer)': dtype for dtype in INTEGER_DTYPES}
    status = {}
    for job in jobs['jobs']:
        name = job['name']
        if name not in expected and name != 'reference':
            continue
        if name in status or job['head_sha'] != revision or job['status'] != 'completed':
            raise ValueError(f'ambiguous or stale quality job {name}')
        status[name] = job['conclusion']
    if status.get('reference') != 'success' or not expected.keys() <= status.keys():
        raise ValueError('missing successful reference or incomplete integer matrix')
    return [dtype for name, dtype in expected.items() if status[name] == 'success']


COMPACT_PAIRS = {('f16_ggml', 'f16_fma'), ('bf16_ggml', 'bf16_fma'), ('bf16_ggml', 'bf16_dot')}


def check_compact_coverage(control, candidate):
    if candidate['effective_isa'] not in ('Avx2', 'Avx512'):
        raise ValueError('compact projections require SIMD')
    if candidate['variant'] == 'bf16_dot' and candidate['effective_isa'] != 'Avx512':
        raise ValueError('native BF16 requires AVX-512')
    dtype = control['variant'].split('_')[0].upper()
    matrices = [tensor for name, tensor in control['inventory'].items()
                if name.startswith('blk.') and len(tensor['shape']) == 2]
    if len(matrices) != 196 or any(t['dtype'] != dtype or t['output_rows'] is not True for t in matrices):
        raise ValueError('invalid compact projection inventory')
    for key in ('compact_projection_calls', 'eligible_prefill_projections'):
        if (any(type(row.get(key)) is not int or row[key] <= 0 or row[key] % 196
                for row in (control, candidate)) or control[key] != candidate[key]):
            raise ValueError(f'invalid matched {key}')
    eligible = control['eligible_prefill_projections']
    for row in (control, candidate):
        tokens = row['actual']['predicted_perplexity_tokens']
        if (type(tokens) is not int or tokens <= 0 or eligible < math.ceil(tokens / 128) * 196
                or eligible > row['compact_projection_calls'] or type(row.get('online_attention')) is not bool):
            raise ValueError('invalid compact score coverage')
        fused = eligible if row['variant'].endswith('_fma') else 0
        native = eligible if row['variant'] == 'bf16_dot' else 0
        if row['fused_float_calls'] != fused or row['native_bf16_calls'] != native:
            raise ValueError('wrong compact prefill arithmetic')


def check_intermediate_chunk(row):
    """Verify the independent 128 + 8 prefill and one-token continuation."""
    variant = row['variant']
    report = row.get('intermediate_chunk')
    counts_rows = variant in ('q4_k_ggml', 'q5_k_ggml', 'q6_k_ggml')
    if not counts_rows and variant not in ('f32_ggml', 'q4_ggml'):
        if report is not None:
            raise ValueError('unexpected strict intermediate chunk on a different path')
        return
    isa, workers = row['effective_isa'], row['effective_threads']
    if (isa not in ('Avx2', 'Avx512') or type(workers) is not int or workers <= 0
            or not isinstance(report, dict)):
        raise ValueError('missing strict intermediate chunk or invalid execution')
    single = workers <= 2
    paired = variant == 'q4_k_ggml' and isa == 'Avx2' and single
    quad = variant in ('q4_k_ggml', 'q5_k_ggml') and isa == 'Avx512' and single
    expected = dict(prompt_tokens=136, chunk_tokens=128, vocabulary=151936,
                    selected_queries=int(single), paired_q4_k_gemv_prefill=5 if paired else 0,
                    paired_q4_k_gemv_decode=196 if paired else 0,
                    quad_affine_gemv_prefill=5 if quad else 0,
                    quad_affine_gemv_decode=196 if quad else 0,
                    k_column_splits_prefill=191 if counts_rows and workers == 2 else 0,
                    k_column_splits_decode=0,
                    q4_short_by_weight=137 if variant == 'q4_ggml' and workers == 2 else 0,
                    q4_short_by_column=54 if variant == 'q4_ggml' and workers == 2 else 0)
    if counts_rows:
        # The first 128 rows skip final Q/O/MLP. On the last eight rows
        # the larger pool keeps all Q rows but uses just one O/MLP row.
        expected.update(counter='panel_rows', full=136*196, optimized=136*191 + (5 if single else 12))
    else:
        expected.update(counter='panel_calls', full=392, optimized=387)
    for field, value in expected.items():
        if type(report.get(field)) is not type(value) or report[field] != value:
            raise ValueError(f'invalid intermediate chunk {field}')
    digests = [report.get('logits_sha256'), report.get('continuation_sha256')]
    for phase in ('prefill_kv', 'decode_kv'):
        cache = report.get(phase)
        if not isinstance(cache, list) or len(cache) != 28:
            raise ValueError(f'incomplete intermediate chunk {phase}')
        for index, layer in enumerate(cache):
            if (not isinstance(layer, dict) or type(layer.get('layer')) is not int
                    or layer['layer'] != index):
                raise ValueError(f'invalid intermediate chunk {phase} layer')
            digests.extend([layer.get('keys_sha256'), layer.get('values_sha256')])
    if (any(not isinstance(d, str) or not re.fullmatch('[0-9a-f]{64}', d) for d in digests)
            or len(set(digests)) != len(digests)):
        raise ValueError('missing or reused intermediate chunk state digest')


def check_q4_coverage(control, candidate):
    """Reconstruct scored_batches from the fixed windows and PIQA continuations."""
    selection = control['protocol'].get('selection')
    if (not isinstance(selection, dict) or selection.get('perplexity_window_tokens') != 129
            or selection.get('perplexity_stride') != 128):
        raise ValueError('invalid Q4_0 scoring windows')
    tokens = selection.get('predicted_perplexity_tokens')
    count = selection.get('piqa_samples')
    chunks = control.get('context_cache_chunks')
    if (control['effective_isa'] not in ('Avx2', 'Avx512')
            or type(chunks) is not int or chunks < 0
            or type(candidate.get('context_cache_chunks')) is not int
            or candidate['context_cache_chunks'] != chunks):
        raise ValueError('inconsistent Q4_0 ISA or cache-only chunks')
    if (type(tokens) is not int or tokens <= 0 or tokens % 128
            or type(count) is not int or count <= 0):
        raise ValueError('invalid Q4_0 scoring protocol')

    # One forward per 128 predictions, one final chunk per context plus
    # its preceding cache-only chunks. The context already predicts the
    # first token of both choices, so a one-token choice adds no forward.
    batches = tokens // 128 + count + chunks
    reference = control['baseline']
    for scores in (reference, control['actual'], candidate['actual']):
        questions = scores.get('questions')
        if (type(scores.get('predicted_perplexity_tokens')) is not int
                or scores['predicted_perplexity_tokens'] != tokens
                or not isinstance(questions, list) or len(questions) != count):
            raise ValueError('incomplete Q4_0 scored workload')
        for i, question in enumerate(questions):
            lengths = question.get('choice_lengths') if isinstance(question, dict) else None
            if (not isinstance(lengths, list) or len(lengths) != 2
                    or any(type(n) is not int or n < 1 for n in lengths)
                    or lengths != reference['questions'][i]['choice_lengths']):
                raise ValueError('inconsistent Q4_0 continuation lengths')
    batches += sum(n > 1 for q in reference['questions'] for n in q['choice_lengths'])

    # Only the strict F32 KV control skips final Q, O and MLP on
    # intermediate context chunks. Quality must run without AMX.
    full = batches * 196
    for row in (control, candidate):
        variant = row['variant']
        strict = {'q4_ggml': full - 5 * chunks, 'q4_q8_kv': full}.get(variant, 0)
        for field, expected in [('strict_q4_panel_calls', strict),
                                ('avx2_q4_panel_calls', full if variant == 'q4_0_integer' else 0),
                                ('vnni_q4_panel_calls', full if variant == 'q4_vnni' else 0),
                                ('amx_panels', 0)]:
            if type(row.get(field)) is not int or row[field] != expected:
                raise ValueError(f'inconsistent {variant} coverage for {field}')


def compare(control, candidate, *, kv_q8=False):
    pairs = {f'{dtype}_ggml': f'{dtype}_integer' for dtype in INTEGER_DTYPES}
    avx2_q4 = candidate['variant'] == 'q4_0_integer'
    pairs['q4_ggml'] = 'q4_0_integer' if avx2_q4 else 'q4_vnni'
    pairs['f32_ggml'] = 'f32_fma'
    if kv_q8:
        pairs = {'q4_ggml': 'q4_q8_kv'}
        if (control.get('kv_storage'), candidate.get('kv_storage')) != ('f32', 'q8_0'):
            raise ValueError('expected F32 and Q8_0 KV on identical strict Q4 activations')
    elif any(row.get('kv_storage', 'f32') != 'f32' for row in (control, candidate)):
        raise ValueError('activation comparisons require F32 KV')
    compact = not kv_q8 and (control['variant'], candidate['variant']) in COMPACT_PAIRS
    if not compact and (control['variant'] not in pairs or pairs[control['variant']] != candidate['variant']):
        raise ValueError('expected matching control and candidate variants, in order')
    for key in ('source_commit', 'artifact_sha256', 'reference_sha256', 'inventory',
                'test_executable_sha256', 'effective_isa', 'effective_threads', 'baseline', 'protocol'):
        if not control[key] or control[key] != candidate[key]:
            raise ValueError(f'paired quality runs differ or lack {key}')
    check_intermediate_chunk(control)
    check_intermediate_chunk(candidate)
    if compact:
        check_compact_coverage(control, candidate)
    if control['variant'] == 'q4_ggml':
        check_q4_coverage(control, candidate)
    for row in (control, candidate):
        if not avx2_q4 and row.get('avx2_q4_panel_calls', 0) != 0:
            raise ValueError('unexpected Q4_0 AVX2 projections')
        for field in ('compact_projection_calls', 'native_bf16_calls'):
            if type(row.get(field, 0)) is not int or (not compact and row.get(field, 0) != 0):
                raise ValueError(f'unexpected {field}')
        fused = row.get('fused_float_calls', 0)
        if type(fused) is not int or (not compact and row['variant'] != 'f32_fma' and fused != 0):
            raise ValueError('unexpected fused float projections')
        if row['variant'] in ('f32_fma', 'f32_ggml'):
            limit = row['protocol']['gates']['maximum_f32_token_nll_error']
            error = row['maximum_independent_token_nll_error']
            if not 0 <= error <= limit or row['effective_isa'] not in ('Avx2', 'Avx512'):
                raise ValueError('independent F32 token likelihood or ISA mismatch')
            if row is candidate:
                tokens = row['actual']['predicted_perplexity_tokens']
                if type(tokens) is not int or tokens <= 0 or fused % 196 or fused < 196 * math.ceil(tokens/128):
                    raise ValueError('incomplete fused projection coverage')
        online = row.get('online_attention', False)
        rows = row.get('online_query_rows', 0)
        if type(online) is not bool or type(rows) is not int or (not online and rows != 0):
            raise ValueError('invalid online attention dispatch')
        if online:
            tokens = row['actual'].get('predicted_perplexity_tokens')
            if (row is control or kv_q8 or row['effective_isa'] not in ('Avx2', 'Avx512')
                    or type(tokens) is not int or tokens <= 0 or rows < 28 * tokens or rows % (8 * 28)):
                raise ValueError('inconsistent online attention coverage')
    failed = []
    for row in (control, candidate):
        print(row['variant'], 'PIQA', row['actual']['correct'], row['actual']['token_normalized_correct'],
              'perplexity ratio', row['perplexity_ratio'], row['status'])
        if (row['artifact_verification_complete'] is not True or row['status'] != 'passed'
                or row['quality_status'] != 'passed' or row['failures']):
            failed.append(row['variant'])
    if kv_q8:
        # Isolate additional loss against the same quantized weights, even
        # when both variants clear the independent F32 reference thresholds.
        for field, limit in [('correct', 'maximum_raw_accuracy_lost_questions'),
                             ('token_normalized_correct', 'maximum_token_normalized_accuracy_lost_questions')]:
            if control['actual'][field] - candidate['actual'][field] > control['protocol']['gates'][limit]:
                failed.append(f'paired {field}')
        perplexities = [row['actual']['perplexity'] for row in (control, candidate)]
        if not all(math.isfinite(v) and v > 0 for v in perplexities):
            raise ValueError('invalid paired perplexity')
        ratio = perplexities[1] / perplexities[0]
        print('Q8_0 KV / F32 KV perplexity', ratio)
        if ratio > 1.02:
            failed.append('paired KV perplexity')
    if failed:
        raise ValueError(f'quality or verification failed for {failed}')


def host_supports_pair(cpuinfo, *, online, vnni, fused=False, avx2_only=False, compact=None):
    # Test each CPU separately. Only the VNNI-specific Q4_0 path requires VNNI.
    flags = [set(line.split(':', 1)[1].split()) for line in cpuinfo.splitlines()
             if line.partition(':')[0].strip() == 'flags' and ':' in line]
    if compact == 'bf16_dot':
        return not avx2_only and bool(flags) and all(
            {'avx2', 'avx512f', 'avx512bw', 'avx512_bf16'} <= f for f in flags)
    if compact is not None:
        if compact not in ('f16_fma', 'bf16_fma'):
            raise ValueError('unknown compact prefill mode')
        fused = True
    return bool(flags) and all(
        'avx2' in f and (not (online or fused) or (not avx2_only and 'avx512f' in f) or 'fma' in f)
        and (compact != 'f16_fma' or (not avx2_only and 'avx512f' in f) or 'f16c' in f)
        and (not vnni or 'avx_vnni' in f or {'avx512f', 'avx512vl', 'avx512_vnni'} <= f)
        for f in flags)


def host_has_vnni(cpuinfo, online=False):
    return host_supports_pair(cpuinfo, online=online, vnni=True)


def main(args):
    if args == ['--integer-formats']:
        formats = qualified_integer_formats(json.load(sys.stdin), os.environ['GITHUB_SHA'])
        print(json.dumps(formats, separators=(',', ':')))
        return
    online = os.environ.get('QUANTINFER_QWEN3_ONLINE_ATTENTION') == 'true'
    if args in (['--check-host'], ['--check-integer-host'], ['--check-fused-host'], ['--check-compact-host']):
        if not host_supports_pair(Path('/proc/cpuinfo').read_text(), online=online, vnni=args == ['--check-host'],
                                  fused=args == ['--check-fused-host'],
                                  compact=os.environ['COMPACT_PREFILL'] if args == ['--check-compact-host'] else None,
                                  avx2_only=os.environ.get('QUANTINFER_QWEN3_AVX2_ONLY') == 'true'):
            raise SystemExit('::error title=Unsupported CPU::Required projection or attention ISA unavailable. No quality pair was measured.')
        return
    kv_q8 = args[:1] == ['--kv-q8']
    if kv_q8:
        args = args[1:]
    if len(args) != 2:
        raise SystemExit('expected control and candidate report paths')
    rows = []
    labels = ('F32 KV control', 'Q8 KV candidate') if kv_q8 else ('F32 control', 'activation candidate')
    for label, name in zip(labels, args):
        if not Path(name).is_file():
            if rows and not kv_q8 and rows[0]['variant'] == 'q4_ggml' and os.getenv('QUANTINFER_QWEN3_TASK_VARIANT') != 'q4_0_integer':
                label = 'VNNI candidate'
            raise SystemExit(f'::error title=Incomplete evaluation::{label} report is missing. Check the scorer log.')
        rows.append(json.loads(Path(name).read_text()))
    if online and rows[1].get('online_attention') is not True:
        raise ValueError('requested online attention was not exercised')
    if os.environ.get('QUANTINFER_QWEN3_AVX2_ONLY') == 'true' and any(
            row['effective_isa'] != 'Avx2' or row.get('requested_isa') != 'Avx2' for row in rows):
        raise ValueError('requested AVX2 quality pair was not exercised')
    compare(*rows, kv_q8=kv_q8)
    # The scorer and the CPU/HTTP jobs both have the independent reference.
    # Keep structural checks usable for local pairs archived without it.
    if 'QUANTINFER_QWEN3_TASK_REFERENCE' in os.environ:
        replay(Path(os.environ['QUANTINFER_QWEN3_TASK_REFERENCE']), rows, revision=os.getenv('GITHUB_SHA'))


if __name__ == '__main__':
    main(sys.argv[1:])
