"""Require all workload shards and recheck every retained process sample."""
import argparse
import json
import math
from pathlib import Path
import runpy

from workload import (LATENCY_LIMIT, RSS_LIMIT, SAMPLE_SPREAD_LIMIT, THROUGHPUT_MINIMUM,
                      compare, digest, generated_tokens, validate_sample)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = runpy.run_path(str(ROOT / 'benches/qwen3-workload.py'), run_name='fixture')
SHARDS = {
    'baseline': ['f32-single-none', 'q8_0-single-none', 'q4_0-single-none'],
    'containers': ['q4_0-single-lz4', 'q4_0-single-zstd', 'q4_0-package-none',
                   'q4_0-package-lz4', 'q4_0-package-zstd'],
    'native-k': ['q4_k-single-none', 'q5_k-single-none', 'q6_k-single-none'],
    'gguf': ['q4_0-gguf-none'],
}
LIMITS = {'latency_ratio': LATENCY_LIMIT, 'minimum_throughput_ratio': THROUGHPUT_MINIMUM,
          'memory_ratio': RSS_LIMIT, 'sample_max_min': SAMPLE_SPREAD_LIMIT, 'steal_fraction': .01}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check_case(directory, entry, case, expected):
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
        row = validate_sample(read(report), generated_tokens(stdout.read_text()), expected,
                              case['cli_sha256'][kind], artifact_hash, scope)
        require(row['metrics']['cpu_execution'] == raw['cpu_execution'], 'dispatch provenance differs')
        require(row['tokens'] == case['tokens'], 'warmup/measured tokens differ')
        if suffix != 'warmup':
            measured[kind].append(row)
    recomputed = compare(measured)
    require(recomputed['status'] == 'passed' and case['status'] == 'passed'
            and not case['failures'], f'raw workload gate failed: {recomputed["failures"]}')
    steal = case['steal_fraction']
    require(isinstance(steal, (float, int)) and math.isfinite(steal) and 0 <= steal <= .01,
            'CPU steal gate failed')
    return {'name': expected['name'], 'ratios': recomputed['current_over_reference']}


def check_summary(path, shard, current, reference):
    report = read(path)
    manifest_path = ROOT / 'model-zoo/manifests/qwen3-0.6b.json'
    manifest = read(manifest_path)
    require(report['status'] == 'passed' and report['long_context'] is True,
            'incomplete/failed workload shard')
    require(report['partial_labels'] == ','.join(SHARDS[shard]), 'shard selection differs')
    require(report['code_commits'] == {'current': current, 'reference': reference}, 'source commit differs')
    require(report['limits'] == LIMITS, 'fixed gates differ')
    require(report['model_id'] == manifest['model_id']
            and report['source_revision'] == manifest['source_revision']
            and report['source_files'] == [*manifest['artifacts'], manifest['weights']]
            and report['source_manifest_sha256'] == digest(manifest_path), 'checkpoint binding differs')
    require(report['driver_sha256'] == digest(ROOT / 'benches/qwen3-workload.py')
            and report['sampler_sha256'] == digest(ROOT / 'benches/workload.py'), 'measurement source differs')
    host = report['host_before']
    require(host['architecture'] == 'x86_64', 'unsupported host architecture')
    threads = len(host['affinity'])
    require(2 <= threads <= 4 and len(set(host['affinity'])) == threads, 'invalid physical-core selection')
    expected = { '-'.join(c[k] for k in ('dtype', 'profile', 'codec')): c
                for c in FIXTURE['configurations'](threads, True) }
    entries = report['artifacts']
    require(len(entries) == len(SHARDS[shard])
            and {e['label'] for e in entries} == set(SHARDS[shard]), 'artifact coverage differs')
    results = []
    for entry in entries:
        config = expected[entry['label']]
        require(entry['configuration'] == json.loads(json.dumps(config)), 'artifact configuration differs')
        require(len(entry['cases']) == len(config['workloads']), 'workload count differs')
        for case, (length, count) in zip(entry['cases'], config['workloads']):
            tokens = FIXTURE['SHORT'] if length == 26 else FIXTURE['LONG_PATTERN'] * (length // 8)
            expected_case = {'name': f'{entry["label"]}-{length}-t{count}',
                             'tokens': tokens, 'threads': count}
            results.append(check_case(path.parent, entry, case, expected_case))
    return {'shard': shard, 'summary_sha256': digest(path), 'host': host,
            'artifacts': len(entries), 'cases': results}


def aggregate(directory, current, reference):
    paths = list(directory.rglob('summary.json'))
    require(len(paths) == len(SHARDS), 'four complete workload shards are required')
    by_selection = {','.join(labels): name for name, labels in SHARDS.items()}
    selected = {}
    for path in paths:
        shard = by_selection.get(read(path).get('partial_labels'))
        require(shard is not None and shard not in selected, 'missing/duplicated/unknown shard')
        selected[shard] = path
    results = [check_summary(path, shard, current, reference) for shard, path in selected.items()]
    artifacts = sum(r['artifacts'] for r in results)
    cases = sum(len(r['cases']) for r in results)
    require(artifacts == 12 and cases == 16, 'full12-artifact/16-workload coverage is required')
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
        args.output.write_text(json.dumps({'passed': False, 'error': str(error)}, indent=2) + '\n')
        raise
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
