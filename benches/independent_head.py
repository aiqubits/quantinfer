"""Fresh-process and Linux file-cache diagnostics for an untied BF16-exact LM head."""
import argparse
import ctypes
import json
import math
import mmap
import os
from pathlib import Path
import statistics
import subprocess
import sys

from workload import (SAMPLE_SPREAD_LIMIT, cpu_counters, digest, execution_identity, generated_tokens,
                      host_report, physical_cpus, steal_fraction)

METRICS = ('model_load_ms', 'resident_rss_kib_after_load', 'peak_rss_kib', 'ttft_ms',
           'profile_decode_tokens_per_sec')
PROMPT = [1, 15043, 29892, 920, 526, 366, 29973, 13, 450, 7483, 310, 278, 3186, 338, 263,
          2218, 322, 2562, 3057, 29889, 13, 512, 437, 591, 306, 451]
PAIRS = 5
TINY_QIF_SHA256 = '016d8ec91f8006204a0b5241eff96c594a0f43eee9cc23f1bd2836f25aee4a4f'


def evict_model(path):
    """Advise only this model file, then count cached pages before the run."""
    with path.open('rb') as handle:
        os.fsync(handle.fileno())
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY) as pages:
            count = (len(pages) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            flags = (ctypes.c_ubyte * count)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(pages))
            mincore = ctypes.CDLL(None, use_errno=True).mincore
            mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
            mincore.restype = ctypes.c_int
            if mincore(address, len(pages), flags):
                raise OSError(ctypes.get_errno(), 'mincore')
            return sum(v & 1 for v in flags)


def validate(row, candidate):
    metrics = row['metrics']
    cpu = metrics['cpu_execution']
    identity = execution_identity(cpu)
    if (identity['effective_threads'] != 2 or identity['effective_isa'] not in ('Avx2', 'Avx512')
            or metrics['shared_lm_head_bytes'] != 0 or cpu.get('tied_bf16_bytes')
            or len(row['tokens']) != 8 or metrics['decode_tokens'] != 8
            or metrics['kv_cache_dtype'] != 'f32' or metrics['kv_cache_bytes'] <= 0
            or metrics['prefill_chunk_size'] != len(PROMPT) or metrics['max_sequence_length'] != 64
            or any(not math.isfinite(metrics[k]) or metrics[k] <= 0 for k in METRICS)):
        raise ValueError('invalid CPU workload, shared output or missing metric')
    size = cpu.get('independent_bf16_bytes', 0)
    if type(size) is not int or (size > 0) != candidate or size < 0:
        raise ValueError('independent BF16 allocation does not match the selected binary')
    for phase, calls in [('prefill', 1), ('decode', 8)]:
        expected = dict(isa=identity['effective_isa'], kernel='independent_bf16_128', calls=calls)
        if cpu.get('independent_bf16_' + phase) != (expected if candidate else None):
            raise ValueError('wrong independent head coverage')
    return identity, size


def summarize(samples):
    if set(samples) != {'baseline', 'candidate'} or any(len(r) != 1 + PAIRS for r in samples.values()):
        raise ValueError('expected warm-up and five measured pairs')
    first = samples['baseline'][0]
    identity, _ = validate(first, False)
    base = first['metrics']['resident_weight_estimate_bytes']
    saved = samples['candidate'][0]['metrics']['cpu_execution']['independent_bf16_bytes']
    medians, noisy = {}, []
    for role, runs in samples.items():
        for row in runs:
            current, size = validate(row, role == 'candidate')
            if (current != identity or row['tokens'] != first['tokens']
                    or row['metrics']['kv_cache_bytes'] != first['metrics']['kv_cache_bytes']
                    or size != (saved if role == 'candidate' else 0)
                    or row['metrics']['resident_weight_estimate_bytes'] + size != base):
                raise ValueError('CPU settings, greedy tokens, KV size or weight accounting changed')
        measured = runs[1:]
        if any(not 0 <= row['steal_fraction'] <= .01 for row in measured):
            noisy.append(role + ' steal')
        if any(row['cached_pages_before_launch'] != 0 for row in measured):
            noisy.append(role + ' residual page cache')
        medians[role] = {}
        for key in METRICS:
            values = [row['metrics'][key] for row in measured]
            medians[role][key] = statistics.median(values)
            if max(values) / min(values) > SAMPLE_SPREAD_LIMIT:
                noisy.append(role + ' ' + key)
    return dict(saved_weight_bytes=saved, medians=medians, stable_cold_samples=not noisy,
                noise=noisy, candidate_over_baseline={
                    k: medians['candidate'][k] / medians['baseline'][k] for k in METRICS})


def require_tinyllama(report):
    """Apply the cold-file requirements only to the pinned TinyLlama pair."""
    if report['model_sha256'] != TINY_QIF_SHA256:
        raise ValueError('unexpected TinyLlama QIF digest')
    summary = report['summary']
    if summary['saved_weight_bytes'] != 32000 * 2048 * 2:
        raise ValueError('unexpected TinyLlama independent head size')
    if not summary['stable_cold_samples']:
        raise ValueError('unstable cold-file samples: ' + ', '.join(summary['noise']))
    if summary['candidate_over_baseline']['resident_rss_kib_after_load'] >= 1:
        raise ValueError('TinyLlama resident RSS did not decrease')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'candidate', 'model', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--tinyllama', action='store_true',
                        help='Require the pinned QIF, stable cold measurements and lower resident RSS')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('Linux mincore is required')
    cores = physical_cpus()[:2]
    if len(cores) != 2:
        parser.error('two Linux physical cores required')
    binaries = {key: getattr(args, key).resolve() for key in ('baseline', 'candidate')}
    args.output.mkdir(exist_ok=False)
    report = dict(source_commit=os.getenv('GITHUB_SHA'), host=host_report(cores), prompt=PROMPT,
                  model_sha256=digest(args.model), binary_sha256={k: digest(v) for k, v in binaries.items()},
                  samples={key: [] for key in binaries})
    if args.tinyllama:
        report['reference_commit'] = os.getenv('REFERENCE')
        if report['model_sha256'] != TINY_QIF_SHA256:
            parser.error('expected the pinned TinyLlama QIF')
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cores)
        for pair in range(1 + PAIRS):
            for role in (binaries if pair % 2 == 0 else reversed(binaries)):
                path = args.output / f'{role}-{pair}.json'
                command = [binaries[role], 'generate', '--input', args.model, '--backend', 'cpu',
                           '--tokens', ','.join(map(str, PROMPT)), '--ignore-eos', '--max-new-tokens', '8',
                           '--temperature', '0', '--max-sequence-length', '64', '--threads', '2',
                           '--kv-cache-dtype', 'f32', '--profile-report', path]
                cached = evict_model(args.model)
                before = cpu_counters(cores)
                result = subprocess.run(command, check=True, timeout=600, stdout=subprocess.PIPE, text=True)
                steal = steal_fraction(before, cpu_counters(cores))
                row = json.loads(path.read_text())
                if (row['artifact_sha256'] != report['model_sha256']
                        or row['cli_sha256'] != report['binary_sha256'][role]):
                    raise ValueError('model or CLI identity changed')
                row.update(tokens=generated_tokens(result.stdout), cached_pages_before_launch=cached,
                           steal_fraction=steal)
                validate(row, role == 'candidate')
                report['samples'][role].append(row)
                print(pair, role, cached, steal, row['metrics']['model_load_ms'], flush=True)
        report['summary'] = summarize(report['samples'])
        print(json.dumps(report['summary'], indent=2))
        if args.tinyllama:
            require_tinyllama(report)
    finally:
        os.sched_setaffinity(0, original)
        (args.output / 'comparison.json').write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
