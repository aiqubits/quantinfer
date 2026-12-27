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


def measure(args, name, prompt, threads, count, label):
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
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
            log.write(result.stdout)
            result.check_returncode()
            report = json.loads(dest.with_suffix('.json').read_text())
            row = report['metrics']
            row['tokens'] = generated_tokens(result.stdout)
            if (row['cpu_execution']['effective_threads'] != threads or row['kv_cache_dtype'] != 'f32'
                    or report['artifact_sha256'] != args.hash):
                raise ValueError('QuantInfer CPU settings or GGUF changed')
    if len(row['tokens']) != count or any(not math.isfinite(row[k]) or row[k] <= 0 for k in METRICS):
        raise ValueError('incomplete output or invalid timing')
    return {k: row[k] for k in (*METRICS, 'tokens')}


def summarize(samples, steal):
    result = {'steal_fraction': steal, 'stable': 0 <= steal <= .01}
    for key, rows in samples.items():
        if len(rows) != 4 or any(r['tokens'] != rows[0]['tokens'] for r in rows):
            raise ValueError(f'{key} has missing runs or nondeterministic greedy tokens')
        result[key] = {}
        for metric in METRICS:
            values = [r[metric] for r in rows[1:]]
            result[key][metric] = statistics.median(values)
            result['stable'] &= max(values)/min(values) <= 1.25
    a, b = (samples[k][0]['tokens'] for k in ('llama', 'quantinfer'))
    result['first_different_token'] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cli', 'llama', 'model', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    args.hash = digest(args.model)
    cpus = physical_cpus()[:2]
    if len(cpus) != 2:
        raise ValueError('two physical cores on one NUMA node required')
    report = dict(host=host_report(cpus), gguf_sha256=args.hash, llama_revision=LLAMA,
                  binary_sha256={k: digest(getattr(args, k)) for k in ('cli', 'llama')}, cases=[])
    for n, threads, count in [(26, 1, 8), (26, 2, 8), (256, 1, 8), (256, 2, 8),
                              (2048, 2, 8), (2048, 2, 128)]:
        selected = cpus[:threads]
        os.sched_setaffinity(0, selected)
        prompt = FIXTURE['SHORT'] if n == 26 else FIXTURE['LONG_PATTERN'] * (n//8)
        samples = {'llama': [], 'quantinfer': []}
        before = cpu_counters(selected)
        for i in range(4):
            for name in (samples if i % 2 == 0 else reversed(samples)):
                label = f'{name}-{n}-{threads}-{count}-{i}'
                print(label, flush=True)
                samples[name].append(measure(args, name, prompt, threads, count, label))
        summary = summarize(samples, steal_fraction(before, cpu_counters(selected)))
        report['cases'].append(dict(prompt=prompt, threads=threads, count=count,
                                    affinity=selected, samples=samples, summary=summary))
        (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if digest(args.model) != args.hash:
        raise ValueError('GGUF modified during comparison')


if __name__ == '__main__':
    main()
