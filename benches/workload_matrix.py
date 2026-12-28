"""Require all workload shards and recheck every retained process sample."""
import argparse
import json
import math
from pathlib import Path
import runpy

from workload import (LATENCY_LIMIT, RSS_LIMIT, SAMPLE_SPREAD_LIMIT, THROUGHPUT_MINIMUM,
                      compare, digest, generated_tokens, steal_fraction, validate_sample)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = runpy.run_path(str(ROOT / 'benches/qwen3-workload.py'), run_name='fixture')
SHARDS = {
    'baseline': ['f32-single-none', 'q8_0-single-none', 'q4_0-single-none'],
    'containers': ['q4_0-single-lz4', 'q4_0-single-zstd', 'q4_0-package-none',
                   'q4_0-package-lz4', 'q4_0-package-zstd'],
    'native-k': ['q4_k-single-none', 'q5_k-single-none', 'q6_k-single-none'],
    'gguf': ['q4_k-gguf-none', 'q5_k-gguf-none', 'q6_k-gguf-none', 'q4_0-gguf-none'],
}
LIMITS = {'latency_ratio': LATENCY_LIMIT, 'minimum_throughput_ratio': THROUGHPUT_MINIMUM,
          'memory_ratio': RSS_LIMIT, 'sample_max_min': SAMPLE_SPREAD_LIMIT, 'steal_fraction': .01}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check_case(directory, entry, case, expected, *, cpus, decode_tokens=8):
    require(case['case'] == expected, 'workload tokens/threads/name differ')
    package = entry['configuration']['profile'] == 'package'
    files = entry['files']
    require(bool(files), 'missing artifact inventory')
    if package:
        hashes = [f['sha256'] for f in files if f['path'] == 'qif.json']
        require(len(hashes) == 1, 'missing or duplicated package manifest')
        artifact_hash, scope = hashes[0], 'manifest'
    else:
        require(len(files) == 1, 'single artifact inventory differs')
        artifact_hash, scope = files[0]['sha256'], 'whole_file'
    labels = {f'{kind}-{suffix}' for kind in ('reference', 'current')
              for suffix in ('warmup', '1', '2', '3')}
    require(len(case['raw']) == 8 and {r['label'] for r in case['raw']} == labels,
            'missing or duplicated raw process sample')
    measured = {'reference': [], 'current': []}
    for raw in case['raw']:
        name = raw['report']
        require(name == raw['label'] + '.json', 'unexpected raw report path')
        report = directory / expected['name'] / name
        stdout = report.with_suffix('.log')
        require(digest(report) == raw['sha256'] and digest(stdout) == raw['stdout_sha256'],
                'raw report or stdout digest differs')
        kind, suffix = raw['label'].split('-')
        process_name = raw['process_report']
        require(process_name == raw['label'] + '.process.json', 'unexpected process report path')
        process_path = report.parent / process_name
        require(digest(process_path) == raw['process_sha256'], 'process report digest differs')
        process = read(process_path)
        require(process['schema_version'] == 1 and process['outcome'] == 'success'
                and process['returncode'] == 0
                and process['binding'] == {'label': raw['label'], 'cli_sha256': case['cli_sha256'][kind],
                                           'artifact_sha256': artifact_hash, 'artifact_digest_scope': scope},
                'process report outcome or identity differs')
        row = validate_sample(read(report), generated_tokens(stdout.read_text()), expected,
                              case['cli_sha256'][kind], artifact_hash, scope, decode_tokens=decode_tokens)
        require(row['metrics']['cpu_execution'] == raw['cpu_execution'], 'dispatch provenance differs')
        require(row['tokens'] == case['tokens'], 'warmup/measured tokens differ')
        if suffix != 'warmup':
            measured[kind].append(row)
    recomputed = compare(measured)
    require(recomputed['status'] == 'passed', f'raw workload gate failed: {recomputed["failures"]}')
    steal = case['steal_fraction']
    measured_steal = steal_fraction(case.get('cpu_before'), case.get('cpu_after'), cpus)
    require(type(steal) in (float, int) and steal == measured_steal and measured_steal <= LIMITS['steal_fraction'],
            'CPU steal gate failed')
    require(case['status'] == 'passed' and case['failures'] == [],
            'upstream case rejected despite passing raw samples')
    return {'name': expected['name'], 'ratios': recomputed['current_over_reference']}


def check_summary(path, shard, current, reference):
    return check_selection(path, shard, SHARDS[shard], current, reference)


class MatrixFailure(ValueError):
    """A complete selection was replayed but at least one gate failed."""

    def __init__(self, shards):
        self.shards = shards
        messages = []
        for shard in shards:
            if not shard['source_passed']:
                messages.append(f"{shard['shard']}: incomplete/failed workload shard")
            messages.extend(f"{case['name']}: {case['error']}" for case in shard['cases'] if 'error' in case)
        super().__init__(' | '.join(messages))


def check_selection(path, shard, labels, current, reference):
    result = replay_selection(path, shard, labels, current, reference)
    if not result['passed']:
        raise MatrixFailure([result])
    return result


def replay_selection(path, shard, labels, current, reference):
    # Reject unbound sources and incomplete inventories before reading samples.
    # An upstream failure still vetoes acceptance after all cases are replayed.
    report = read(path)
    manifest_path = ROOT / 'model-zoo/manifests/qwen3-0.6b.json'
    manifest = read(manifest_path)
    require(report['long_context'] is True, 'incomplete workload shard')
    source_passed = report['status'] == 'passed'
    require(report['partial_labels'] == ','.join(labels), 'shard selection differs')
    require(report['code_commits'] == {'current': current, 'reference': reference}, 'source commit differs')
    require(report['limits'] == LIMITS, 'fixed gates differ')
    require(report['model_id'] == manifest['model_id']
            and report['source_revision'] == manifest['source_revision']
            and report['source_files'] == [*manifest['artifacts'], manifest['weights']]
            and report['source_manifest_sha256'] == digest(manifest_path), 'checkpoint binding differs')
    require(report['driver_sha256'] == digest(ROOT / 'benches/qwen3-workload.py')
            and report['sampler_sha256'] == digest(ROOT / 'benches/workload.py')
            and report['process_telemetry_sha256'] == digest(ROOT / 'benches/process_telemetry.py'),
            'measurement source differs')
    host = report['host_before']
    require(host['architecture'] == 'x86_64', 'unsupported host architecture')
    threads = len(host['affinity'])
    require(2 <= threads <= 4 and len(set(host['affinity'])) == threads, 'invalid physical-core selection')
    ggml_pair = shard == 'q4-prefill' and labels == ['q4_0-gguf-none']
    expected = {'-'.join(c[k] for k in ('dtype', 'profile', 'codec')): c
                for c in FIXTURE['configurations'](threads, True, ggml_pair=ggml_pair)}
    entries = report['artifacts']
    require(len(entries) == len(labels)
            and {e['label'] for e in entries} == set(labels), 'artifact coverage differs')
    results = []
    for entry in entries:
        config = expected[entry['label']]
        require(entry['configuration'] == json.loads(json.dumps(config)), 'artifact configuration differs')
        require(len(entry['cases']) == len(config['workloads']), 'workload count differs')
        for case, (length, count) in zip(entry['cases'], config['workloads']):
            tokens = FIXTURE['SHORT'] if length == 26 else FIXTURE['LONG_PATTERN'] * (length // 8)
            expected_case = {'name': f'{entry["label"]}-{length}-t{count}',
                             'tokens': tokens, 'threads': count}
            try:
                results.append(check_case(path.parent, entry, case, expected_case, cpus=host['affinity']))
            except (ValueError, KeyError, OSError, TypeError) as error:
                results.append({'name': expected_case['name'], 'error': str(error)})
    return {'shard': shard, 'summary_sha256': digest(path), 'host': host,
            'source_passed': source_passed,
            'passed': source_passed and all('error' not in case for case in results),
            'artifacts': len(entries), 'cases': results}


def check_k_quality(directory, current):
    for dtype in ('q4_k', 'q5_k', 'q6_k'):
        paths = list(directory.rglob(f'k-simd/{dtype}-quality.json'))
        require(len(paths) == 1, 'missing/duplicate K numerical report')
        report = read(paths[0])
        require(report['source_commit'] == current and report['passed'] is True
                and report['output_rows'] is True, 'K quality source/status differs')
        require(report['source_revision'] == read(ROOT / 'model-zoo/manifests/qwen3-0.6b.json')['source_revision'],
                'K checkpoint differs')
        rows = report['workloads']
        isas = {r['isa'] for r in rows}
        require('Scalar' in isas and bool(isas & {'Avx2', 'Avx512'})
                and isas <= {'Scalar', 'Avx2', 'Avx512'}, 'K x86 ISA coverage differs')
        expected = {(isa, t, c, n) for isa in isas for t in (1, 4)
                    for c, n in (('english', 26), ('long_prefill', 256))}
        actual = {(r['isa'], r['requested_threads'], r['case'], r['prompt_tokens']) for r in rows}
        require(actual == expected and len(rows) == len(expected), 'K numerical workload coverage differs')
        for row in rows:
            require(row['effective_threads'] == row['requested_threads'] and row['kernels']
                    and row['decode_steps'] == 4 and row['prefill_chunk_size'] == 32,
                    'K numerical execution differs')
            for key in ('max_logit_error', 'max_kv_error'):
                value = row[key]
                require(math.isfinite(value) and 0 <= value <= .001, 'K numerical error gate failed')


def aggregate(directory, current, reference):
    paths = list(directory.rglob('summary.json'))
    require(len(paths) == len(SHARDS), 'four complete workload shards are required')
    by_selection = {','.join(labels): name for name, labels in SHARDS.items()}
    selected = {}
    for path in paths:
        shard = by_selection.get(read(path).get('partial_labels'))
        require(shard is not None and shard not in selected, 'missing/duplicated/unknown shard')
        selected[shard] = path
    results = [replay_selection(path, shard, SHARDS[shard], current, reference)
               for shard, path in selected.items()]
    check_k_quality(directory, current)
    artifacts = sum(r['artifacts'] for r in results)
    cases = sum(len(r['cases']) for r in results)
    require(artifacts == 15 and cases == 19, 'full15-artifact/19-workload coverage is required')
    if not all(r['passed'] for r in results):
        raise MatrixFailure(results)
    return {'passed': True, 'current_commit': current, 'reference_commit': reference,
            'artifacts': artifacts, 'workloads': cases, 'limits': LIMITS,
            'scope': 'Within each case both binaries use one host; hosts/ISAs may differ across shards.',
            'shards': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--current-commit', required=True)
    parser.add_argument('--reference-commit', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = aggregate(args.directory, args.current_commit, args.reference_commit)
    except (ValueError, KeyError, OSError, TypeError) as error:
        result = {'passed': False, 'error': str(error)}
        if isinstance(error, MatrixFailure):
            failed = [case['name'] for shard in error.shards for case in shard['cases'] if 'error' in case]
            result.update(current_commit=args.current_commit, reference_commit=args.reference_commit,
                          limits=LIMITS, shards=error.shards, failed_cases=failed)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        raise
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
