"""Additional Q4_0 2K gate against the base of the optimization branch."""
import argparse
import json
from pathlib import Path
import re

from workload import digest
from workload_matrix import check_selection, read, require

MAX_TTFT_RATIO = 0.85
LABEL = 'q4_0-single-none'
LONG = LABEL + '-2048-t2'


def check_dispatch(case):
    # Per layer Q/K/V/O and gate/up/down have 12,288 output channels.
    expected = {'kernel': 'q4_0_native_packed_4x32', 'rows': 4, 'columns': 32,
                'tiles': len(case['case']['tokens']) // 4 * 28 * (12288 // 32)}
    for row in case['raw']:
        cpu = row['cpu_execution']
        require(cpu['effective_isa'] in ('Avx2', 'Avx512'), 'expected x86 SIMD')
        if row['label'].startswith('current-'):
            require(cpu.get('packed_q4_prefill') == expected, 'missing or wrong SIMD tile count')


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


def verify(directory, current, reference):
    path = directory / 'summary.json'
    require(current != reference and all(re.fullmatch('[0-9a-f]{40}', sha)
                                         for sha in (current, reference)), 'invalid commit pair')
    report = check_selection(path, 'q4-prefill', [LABEL], current, reference)
    require(len(report['host']['affinity']) == 2, 'expected two physical cores')
    entry = read(path)['artifacts'][0]
    for case in entry['cases']:
        check_dispatch(case)
    probes = [directory / f'{name}-state.json' for name in ('reference', 'current')]
    check_states(entry, *map(read, probes))
    ratio = next(row['ratios']['ttft_ms'] for row in report['cases'] if row['name'] == LONG)
    require(ratio <= MAX_TTFT_RATIO, f'2K TTFT ratio {ratio} exceeds {MAX_TTFT_RATIO}')
    return {**report, 'base': reference, 'candidate': current, 'ttft_ratio': ratio,
            'maximum_ratio': MAX_TTFT_RATIO, 'probe_sha256': {p.name: digest(p) for p in probes},
            'passed': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--current', required=True)
    parser.add_argument('--reference', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.current, args.reference), indent=2, allow_nan=False))
