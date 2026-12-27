"""Additional Q4_0 2K gate against an explicit baseline commit."""
import argparse
import json
from pathlib import Path
import re

from workload import digest, execution_identity
from workload_matrix import ROOT, check_selection, read, require

MAX_TTFT_RATIO = 0.85
LABEL = 'q4_0-single-none'
LONG = LABEL + '-2048-t2'
GQA_REFERENCE = 'e7ca0a231e3f25e2d153a07797fdf984907f1a88'


def check_mode(mode, reference):
    require(mode in ('q4', 'gqa'), 'unknown prefill comparison')
    if mode == 'gqa':
        require(reference == GQA_REFERENCE, f'GQA requires the post-Q4 baseline {GQA_REFERENCE}')


def check_build(directory, summary):
    """Bind every timed CLI to the same build, including warmups checked by check_selection."""
    manifest = directory.parent / 'build.sha256'
    require(manifest.is_file(), 'missing build.sha256 next to the paired directory')
    builds = {}
    for line in manifest.read_text().splitlines():
        sha, separator, name = line.partition('  ')
        require(separator and name and re.fullmatch('[0-9a-f]{64}', sha), 'invalid build digest')
        # Reference paths contain the absolute RUNNER_TEMP directory. Treat them
        # only as labels, never as paths to open on the verifying machine.
        if Path(name).is_absolute():
            prefix, marker, tail = name.rpartition('/ref/target/release/')
            require(prefix and marker and tail, 'unexpected reference build label')
            name = 'ref/target/release/' + tail
        require(name not in builds, 'duplicate build label')
        builds[name] = sha

    probe = 'crates/quantinfer/examples/q4_prefill_state.rs'
    release = 'target/release/'
    cli = release + 'quantinfer-cli'
    replay = release + 'examples/q4_prefill_state'
    converter = release + 'quantinfer-convert'
    require(set(builds) == {probe, cli, converter, replay, 'ref/' + cli, 'ref/' + replay},
            'incomplete or unexpected build inventory')
    require(builds[probe] == digest(ROOT / probe), 'state probe source differs')
    require(builds[converter] == summary['converter_sha256'], 'converter build differs')
    expected = {'current': builds[cli], 'reference': builds['ref/' + cli]}
    for case in summary['artifacts'][0]['cases']:
        require(case['cli_sha256'] == expected, 'CLI build differs between inventory and sample')


def check_dispatch(case, mode):
    # Per layer Q/K/V/O and gate/up/down have 12,288 output channels.
    expected = {'kernel': 'q4_0_native_packed_4x32', 'rows': 4, 'columns': 32,
                'tiles': len(case['case']['tokens']) // 4 * 28 * (12288 // 32)}
    first = case['raw'][0]['cpu_execution']
    for row in case['raw']:
        cpu = row['cpu_execution']
        require(cpu['effective_isa'] in ('Avx2', 'Avx512'), 'expected x86 SIMD')
        current = row['label'].startswith('current-')
        if current or mode == 'gqa':
            require(cpu.get('packed_q4_prefill') == expected, 'missing or wrong SIMD tile count')
        if mode == 'gqa':
            require(execution_identity(cpu) == execution_identity(first)
                    and cpu['matmul_dispatch'] == first['matmul_dispatch'],
                    'GQA comparison changed CPU or matrix dispatch')
            if current and case['case']['name'] == LONG:
                # Per layer: two scalar chunks, then six 124-row and eight
                # 120-row prefixes. Count complete tokens, not query heads.
                require(cpu.get('gqa_prefill') == {'kernel': 'gqa_4x2', 'isa': 'Avx2',
                                                   'query_rows': 28 * (6 * 124 + 8 * 120)},
                        'missing or wrong GQA dispatch')
            else:
                require('gqa_prefill' not in cpu, 'unexpected GQA dispatch on reference or short input')


def check_states(entry, reference, current):
    require(reference == current, 'Q4 model state differs')
    require(current['artifact_sha256'] == entry['files'][0]['sha256'], 'QIF digest differs')
    expected = [c for c in entry['cases'] if c['case']['threads'] == 2]
    require(len(expected) == len(current['cases']) == 3, 'missing state snapshots')
    for sample, state in zip(expected, current['cases']):
        require(current['threads'] == 2 and all(row['cpu_execution']['effective_isa'] == current['isa']
                                               for row in sample['raw']), 'probe CPU differs')
        require(state['length'] == len(sample['case']['tokens']) and state['tokens'] == sample['tokens'],
                'probe prompt or output differs')
        require(len(state['logits']) == 9 and len(state['kv']) == 28
                and all(len(pair) == 2 for pair in state['kv']), 'incomplete logits or KV')
        hashes = state['logits'] + [h for pair in state['kv'] for h in pair]
        require(all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes), 'invalid state digest')


def verify(directory, current, reference, mode='q4'):
    check_mode(mode, reference)
    path = directory / 'summary.json'
    require(current != reference and all(re.fullmatch('[0-9a-f]{40}', sha)
                                         for sha in (current, reference)), 'invalid commit pair')
    report = check_selection(path, 'q4-prefill', [LABEL], current, reference)
    require(len(report['host']['affinity']) == 2, 'expected two physical cores')
    summary = read(path)
    check_build(directory, summary)
    entry = summary['artifacts'][0]
    for case in entry['cases']:
        check_dispatch(case, mode)
    probes = [directory / f'{name}-state.json' for name in ('reference', 'current')]
    check_states(entry, *map(read, probes))
    ratio = next(row['ratios']['ttft_ms'] for row in report['cases'] if row['name'] == LONG)
    require(ratio <= MAX_TTFT_RATIO, f'2K TTFT ratio {ratio} exceeds {MAX_TTFT_RATIO}')
    return {**report, 'mode': mode, 'base': reference, 'candidate': current, 'ttft_ratio': ratio,
            'maximum_ratio': MAX_TTFT_RATIO, 'probe_sha256': {p.name: digest(p) for p in probes},
            'passed': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--mode', choices=('q4', 'gqa'), default='q4')
    parser.add_argument('--current', required=True)
    parser.add_argument('--reference', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.current, args.reference, args.mode), indent=2, allow_nan=False))
