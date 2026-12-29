"""Recompute paired Qwen3 quality gates from the independent reference and token losses."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def token_digest(data):
    return digest(json.dumps(data, sort_keys=True, separators=(',', ':')).encode())


def same_number(value, expected, name):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError(f'inconsistent {name}')


def same_count(record, name, expected):
    if type(record.get(name)) is not int or record[name] != expected:
        raise ValueError(f'inconsistent {name}, expected {expected}')


def losses(values, length):
    if (not isinstance(values, list) or len(values) != length or length < 1
            or not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values)):
        raise ValueError('invalid token loss or incomplete score sequence')
    return values


def scores(reference, summary, windows, tasks):
    """Reconstruct every WikiText window and both PIQA decisions, including ties."""
    flat = []
    for window, values in zip(reference['perplexity_windows'], windows, strict=True):
        flat.extend(losses(values, len(window) - 1))
    same_count(summary, 'predicted_perplexity_tokens', len(flat))
    mean = math.fsum(flat) / len(flat)
    same_number(summary['mean_nll'], mean, 'mean NLL')
    same_number(summary['perplexity'], math.exp(mean), 'perplexity')
    raw = normalized = 0
    for i, (task, pair, result) in enumerate(zip(reference['tasks'], tasks, summary['questions'], strict=True)):
        same_count(result, 'index', i)
        same_count(result, 'label', task['label'])
        totals, averages = [], []
        for choice, values, length, total, average in zip(task['choices'], pair, result['choice_lengths'],
                                                         result['nll'], result['token_normalized_nll'], strict=True):
            if type(length) is not int or length != len(choice):
                raise ValueError('incorrect PIQA continuation length')
            flat.extend(losses(values, length))
            # Preserve the scorer's left-to-right sum for near ties.
            score = 0.
            for value in values:
                score += value
            same_number(total, score, 'PIQA NLL')
            same_number(average, score / length, 'normalized PIQA NLL')
            totals.append(score)
            averages.append(score / length)
        prediction = int(totals[1] < totals[0])
        norm_prediction = int(averages[1] < averages[0])
        same_count(result, 'prediction', prediction)
        same_count(result, 'token_normalized_prediction', norm_prediction)
        raw += prediction == task['label']
        normalized += norm_prediction == task['label']
    same_count(summary, 'correct', raw)
    same_count(summary, 'token_normalized_correct', normalized)
    return mean, flat


def check_inputs(reference, selection):
    windows = reference['perplexity_windows']
    tasks = reference['tasks']
    stride = selection['perplexity_stride']
    if (len(windows) * stride != selection['predicted_perplexity_tokens']
            or any(len(w) != stride + 1 for w in windows)
            or any(a[-1] != b[0] for a, b in zip(windows, windows[1:]))
            or len(tasks) != selection['piqa_samples']):
        raise ValueError('incomplete reference cohort or disjoint WikiText windows')
    tokens = [windows[0][0]] + [t for window in windows for t in window[1:]]
    inputs = [dict(task) for task in tasks]
    batches = [stride] * len(windows)
    chunks = 0
    for i, task in enumerate(inputs):
        task.pop('reference_nll')
        same_count(task, 'index', i)
        n = len(task['context_tokens'])
        if (not n or type(task['label']) is not int or task['label'] not in (0, 1)
                or len(task['choices']) != 2
                or any(not c or n + len(c) > selection['maximum_context'] for c in task['choices'])):
            raise ValueError('invalid reference task')
        chunks += (n - 1) // 128
        batches.extend(min(n - offset, 128) for offset in range(0, n, 128))
        batches.extend(len(c) - 1 for c in task['choices'] if len(c) > 1)
    for name, values in [('perplexity', tokens), ('piqa', inputs)]:
        if token_digest(values) != reference['token_inputs_sha256'][name]:
            raise ValueError(f'changed {name} evaluation inputs')
    return batches, chunks


def check_coverage(row, batches, chunks, extra):
    same_count(row, 'context_cache_chunks', chunks)
    eligible = sum(n >= 8 for n in batches) * 196
    same_count(row, 'eligible_prefill_projections', eligible)
    online = sum(n // 8 * 8 for n in batches) * 28 if row['online_attention'] else 0
    same_count(row, 'online_query_rows', online)
    variant = row['variant']
    full = len(batches) * 196
    # Q4_0 paths are checked against their exact counts by compare().
    if variant not in ('q4_ggml', 'q4_0_integer', 'q4_vnni', 'q4_q8_kv'):
        for key in ('strict_q4_panel_calls', 'avx2_q4_panel_calls', 'vnni_q4_panel_calls', 'amx_panels'):
            same_count(row, key, 0)
    same_count(row, 'fused_float_calls', eligible if variant.endswith('_fma') else 0)
    same_count(row, 'compact_projection_calls', full if variant.startswith(('f16_', 'bf16_')) else 0)
    formats = ('q4_k_integer', 'q5_k_integer', 'q6_k_integer', 'q8_0_integer')
    for name, count in zip(formats, row['integer_projection_calls'], strict=True):
        if type(count) is not int or count != (full if variant == name else 0):
            raise ValueError(f'wrong {name} projection count')
    k = variant in formats[:3]
    same_count(row, 'k_input_batches', len(batches) * 112 if k else 0)
    workers = row['effective_threads']
    if type(workers) is not int or workers <= 0 or row['effective_isa'] not in ('Avx2', 'Avx512'):
        raise ValueError('invalid x86 scoring backend')
    # Strict intermediate chunks omit Q/O/MLP. In the last context
    # chunk O and MLP use just one row, as does Q with <=2 workers.
    strict_rows = sum(batches) * 196 - 4 * extra - (extra if workers <= 2 else chunks * 128)
    for name, field in [('q4_k_ggml', 'q4_k_panel_rows'), ('q5_k_ggml', 'q5_panel_rows'),
                        ('q6_k_ggml', 'q6_panel_rows')]:
        same_count(row, field, strict_rows if variant == name else 0)
    float_calls = 0
    if workers <= 2 and variant in ('f32_ggml', 'f32_fma'):
        float_calls = full - 5 * chunks if variant == 'f32_ggml' else full
    same_count(row, 'f32_panel_calls', float_calls)
    panel_rows = sum(n for n in batches if (24 <= n <= 32 and workers <= 2)
                     or (n in (64, 96, 128) and workers <= n // 32))
    same_count(row, 'k_panel_rows', panel_rows * 196 if k else 0)


def replay(reference_path, rows, *, revision=None):
    data = reference_path.read_bytes()
    reference = json.loads(data)
    cohort = rows[0]['cohort']
    if cohort not in ('standard', 'extended'):
        raise ValueError('unrecognized public evaluation cohort')
    filename = 'protocol.json' if cohort == 'standard' else 'protocol-extended.json'
    frozen = (ROOT / 'tests/fixtures/qwen3-quality' / filename).read_bytes()
    protocol = json.loads(frozen)
    gates = protocol['gates']
    if (reference['status'] != 'reference_complete' or not reference['source_commit']
            or (revision and reference['source_commit'] != revision)
            or reference['driver_sha256'] != digest((ROOT / 'tests/conformance/qwen3_task_reference.py').read_bytes())
            or reference['model_manifest_sha256'] != digest((ROOT / protocol['model_manifest']).read_bytes())):
        raise ValueError('independent reference does not match this evaluation')
    for record in (reference, *rows):
        if record['protocol'] != protocol or record['protocol_sha256'] != digest(frozen):
            raise ValueError('changed public quality protocol')
    batches, chunks = check_inputs(reference, protocol['selection'])
    extra = sum(len(t['context_tokens']) - 1 for t in reference['tasks'])
    scorer = digest((ROOT / 'crates/quantinfer/tests/qwen3_task_quality.rs').read_bytes())
    for row in rows:
        if (row['cohort'] != cohort or row['source_commit'] != reference['source_commit']
                or row['reference_sha256'] != digest(data) or row['test_source_sha256'] != scorer):
            raise ValueError('quality report has different reference or scorer')
        check_coverage(row, batches, chunks, extra)
        mean, expected = scores(reference, row['baseline'], reference['perplexity_nll'],
                                [task['reference_nll'] for task in reference['tasks']])
        observed, actual = scores(reference, row['actual'], row['perplexity_token_nll'], row['task_token_nll'])
        maximum = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
        same_number(row['maximum_independent_token_nll_error'], maximum, 'maximum token NLL error')
        ratio = math.exp(observed - mean)
        same_number(row['perplexity_ratio'], ratio, 'perplexity ratio')
        if (ratio > gates['maximum_perplexity_ratio']
                or (row['variant'].startswith('f32_') and maximum > gates['maximum_f32_token_nll_error'])):
            raise ValueError('recomputed likelihood exceeds frozen limit')
        for metric, limit in [('correct', 'maximum_raw_accuracy_lost_questions'),
                              ('token_normalized_correct', 'maximum_token_normalized_accuracy_lost_questions')]:
            if row['baseline'][metric] - row['actual'][metric] > gates[limit]:
                raise ValueError(f'recomputed PIQA {metric} below frozen limit')
