"""Comparable greedy CPU timings on exactly one GGUF. Never a native QIF gate."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess

from workload import (cpu_counters, digest, generated_tokens, host_report, physical_cpus,
                      steal_fraction)

FIXTURE = runpy.run_path(str(Path(__file__).with_name("qwen3-workload.py")))
METRICS = ('prefill_ms', 'ttft_ms', 'profile_decode_tokens_per_sec')
LLAMA = '0ec4027a2a0183de87c007069adddc06e665f7de'


def measure(args, name, prompt, threads, count, label, *, trace=False):
    dest = args.output / label
    with dest.with_suffix('.log').open('w') as log:
        if name == 'llama':
            result = subprocess.run([args.llama, args.model, str(threads), str(count)],
                                    input=' '.join(map(str, prompt)), text=True, capture_output=True,
                                    timeout=3600)
            log.write(result.stderr)
            result.check_returncode()
            row = json.loads(result.stdout)
        else:
            command = [args.cli, 'generate', '--input', args.model, '--backend', 'cpu',
                       '--tokens', ','.join(map(str, prompt)), '--threads', str(threads),
                       '--max-new-tokens', str(count), '--max-sequence-length', str(len(prompt)+count+8),
                       '--kv-cache-dtype', 'f32', '--temperature', '0', '--ignore-eos',
                       '--prefill-chunk-size', '128', '--profile-report', dest.with_suffix('.json')]
            if trace:
                command.append('--trace-cpu-operators')
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
            log.write(result.stdout)
            result.check_returncode()
            report = json.loads(dest.with_suffix('.json').read_text())
            row = report['metrics']
            row['tokens'] = generated_tokens(result.stdout)
            if (row['cpu_execution']['effective_threads'] != threads or row['kv_cache_dtype'] != 'f32'
                    or row['prefill_chunk_size'] != min(128, len(prompt)) or report['cli_sha256'] != args.cli_hash
                    or report['artifact_sha256'] != args.hash):
                raise ValueError('QuantInfer CPU settings or GGUF changed')
    if len(row['tokens']) != count or any(not math.isfinite(row[k]) or row[k] <= 0 for k in METRICS):
        raise ValueError('incomplete output or invalid timing')
    if trace:
        return row['cpu_execution']['operator_timings']
    return {k: row[k] for k in (*METRICS, 'tokens')}


def summarize(samples, steal, pairs=3):
    if set(samples) != {'llama', 'quantinfer'} or pairs not in (3, 5):
        raise ValueError('expected two runtimes and three or five pairs')
    result = {'steal_fraction': steal, 'stable': 0 <= steal <= .01}
    for key, rows in samples.items():
        if (len(rows) != pairs + 1 or len(rows[0]['tokens']) < 2
                or any(r['tokens'] != rows[0]['tokens'] for r in rows)
                or any(not math.isfinite(r[k]) or r[k] <= 0 for r in rows for k in METRICS)):
            raise ValueError(f'{key} has missing runs or nondeterministic greedy tokens')
        result[key] = {}
        # TTFT already includes token 1. Combine within each sample before
        # taking the median, preserving correlations between the two phases.
        for metric in (*METRICS, 'request_ms'):
            if metric == 'request_ms':
                values = [r['ttft_ms'] + 1000 * (len(r['tokens']) - 1) /
                          r['profile_decode_tokens_per_sec'] for r in rows[1:]]
            else:
                values = [r[metric] for r in rows[1:]]
            result[key][metric] = statistics.median(values)
            result['stable'] &= max(values)/min(values) <= 1.25
    a, b = (samples[k][0]['tokens'] for k in ('llama', 'quantinfer'))
    if len(a) != len(b):
        raise ValueError('output lengths differ')
    result['first_different_token'] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return result


def assess(summary, length, dtype):
    ratios = {k: summary['quantinfer'][k] / summary['llama'][k]
              for k in (*METRICS, 'request_ms')}
    failures = []
    if not summary['stable']:
        failures.append('unstable measurements')
    if summary['first_different_token'] is not None:
        failures.append('greedy token divergence')
    speed = 'profile_decode_tokens_per_sec'
    target = .95
    if dtype == 'q4_0':
        target = 1.1 if length >= 2048 else 1.
        failures.extend(k for k in ('ttft_ms', 'prefill_ms', 'request_ms') if ratios[k] > 1.1)
    if ratios[speed] < target:
        failures.append(speed)
    return dict(quantinfer_over_llama=ratios, failures=failures,
                minimum_decode_ratio=target, passed=not failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cli', 'llama', 'model', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--dtype', choices=('q4_0','q8_0','q4_k','q5_k','q6_k','f32'), default='q4_0')
    parser.add_argument('--accept', action='store_true', help='five measured pairs, enforce speed gates')
    parser.add_argument('--trace', action='store_true', help='extra untimed QuantInfer operator profile')
    args = parser.parse_args()
    args.cli_hash = digest(args.cli)
    pairs = 5 if args.accept else 3
    args.output.mkdir(exist_ok=False)
    args.hash = digest(args.model)
    cpus = physical_cpus()[:2]
    if len(cpus) != 2:
        raise ValueError('two physical cores on one NUMA node required')
    report = dict(source_commit=os.environ.get('GITHUB_SHA'), dtype=args.dtype,
                  mode='accept' if args.accept else 'diagnostic', measured_pairs=pairs,
                  host=host_report(cpus), gguf_sha256=args.hash, llama_revision=LLAMA,
                  binary_sha256={k: digest(getattr(args, k)) for k in ('cli', 'llama')}, cases=[])
    for n, threads, count in [(26, 1, 8), (26, 2, 8), (256, 1, 8), (256, 2, 8),
                              (2048, 2, 8), (2048, 2, 128)]:
        selected = cpus[:threads]
        os.sched_setaffinity(0, selected)
        prompt = FIXTURE['SHORT'] if n == 26 else FIXTURE['LONG_PATTERN'] * (n//8)
        samples = {'llama': [], 'quantinfer': []}
        before = cpu_counters(selected)
        for i in range(pairs + 1):
            for name in (samples if i % 2 == 0 else reversed(samples)):
                label = f'{name}-{n}-{threads}-{count}-{i}'
                print(label, flush=True)
                samples[name].append(measure(args, name, prompt, threads, count, label))
        summary = summarize(samples, steal_fraction(before, cpu_counters(selected)), pairs)
        gate = assess(summary, n, args.dtype)
        print(f'{n=} {threads=} {count=} {gate}', flush=True)
        report['cases'].append(dict(prompt=prompt, threads=threads, count=count,
                                    affinity=selected, samples=samples, summary=summary, gate=gate))
        if args.trace:
            report['cases'][-1]['operator_timings'] = measure(
                args, 'quantinfer', prompt, threads, count, f'trace-{n}-{threads}-{count}', trace=True)
        (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if digest(args.model) != args.hash:
        raise ValueError('GGUF modified during comparison')
    report['all_targets_met'] = all(c['gate']['passed'] for c in report['cases'])
    report['accepted'] = args.accept and report['all_targets_met']
    (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.accept and not report['accepted']:
        raise SystemExit('CPU comparison failed. See comparison.json for all samples and gates.')


if __name__ == '__main__':
    main()
