"""Validate the native QKV samples from check_amx.sh and summarize each worker count."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median

from workload import host_report


def measurements(log, require_native=False):
    rows = {}
    seen = set()
    for line in log.splitlines():
        if not line.startswith('AMX QKV '):
            continue
        match = re.fullmatch(r'AMX QKV threads=([12]) (.+)', line)
        if not match or match[1] in seen:
            raise ValueError('malformed or duplicate AMX QKV record')
        seen.add(match[1])
        if match[2] == 'skipped because worker support is incomplete':
            continue
        raw = re.fullmatch(r'panels=24 pairs=9 vnni_ns=(\[.*?\]) amx_ns=(\[.*?\])', match[2])
        if not raw:
            raise ValueError('incomplete AMX QKV coverage')
        vnni, amx = map(json.loads, raw.groups())
        if any(len(xs) != 9 or any(type(t) is not int or t <= 0 for t in xs)
               for xs in (vnni, amx)):
            raise ValueError('expected nine positive integer durations per kernel')
        # Pair by round before taking medians. Sorting the two lists separately
        # would lose the benefit of alternating which kernel runs first.
        ratios = [a / v for a, v in zip(amx, vnni)]
        rows[int(match[1])] = (median(vnni), median(amx), median(ratios),
                               sum(a < v for a, v in zip(amx, vnni)))
    if require_native and rows.keys() != {1, 2}:
        raise ValueError('native AMX QKV requires both thread counts')
    return rows


NATIVE_DISPATCH = [
    'verified native AMX-INT8',
    'AMX projection threads=2 single_panels=2 pool_panels=2',
    'AMX group threads=1 panels=6 vnni_calls=0',
    'AMX group threads=2 panels=6 vnni_calls=0',
]


def native_evidence(log, commit, host):
    """Retain only the native test results, never arbitrary build log lines."""
    records = [s for s in log.splitlines() if s.startswith(('verified native AMX', 'AMX '))]
    dispatch = [s for s in records if not s.startswith('AMX QKV ')]
    if sorted(dispatch) != sorted(NATIVE_DISPATCH):
        raise ValueError('incomplete or inconsistent native AMX dispatch')
    measurements('\n'.join(records), require_native=True)
    if not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('missing native AMX commit')
    return dict(source_commit=commit, host=host, records=records)


def replay_native(evidence, comparison):
    """Bind a native QKV probe to the corresponding CLI comparison."""
    allowed = evidence['host']['affinity']
    cpus = comparison['host']['affinity']
    if (comparison['require_amx'] is not True or comparison['dtype'] != 'q4_0'
            or comparison['activation']['mode'] != 'q8_vnni'
            or comparison['source_commit'] != evidence['source_commit']):
        raise ValueError('native AMX comparison or commit mismatch')
    for key in ('architecture', 'kernel', 'glibc', 'cpu_model'):
        if not evidence['host'][key] or evidence['host'][key] != comparison['host'][key]:
            raise ValueError(f'native AMX host mismatch: {key}')
    # The QKV diagnostic uses all allowed CPUs. The request benchmark pins
    # its pair separately, so its mask can be smaller on the same host.
    if (not cpus or any(type(i) is not int or i < 0 for i in [*allowed, *cpus])
            or len(set(cpus)) != len(cpus) or len(set(allowed)) != len(allowed)
            or not set(cpus) <= set(allowed)):
        raise ValueError('native AMX CPU affinity mismatch')
    log = '\n'.join(evidence['records'])
    if native_evidence(log, evidence['source_commit'], evidence['host']) != evidence:
        raise ValueError('unexpected native AMX records')
    return measurements(log, require_native=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--require-native', action='store_true')
    parser.add_argument('--current-host', action='store_true',
                        help='include host metadata only when measuring on this machine')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--archive', type=Path, help='save native test records on this Actions runner')
    mode.add_argument('--comparison', type=Path, help='replay a native archive with its comparison.json')
    args = parser.parse_args()
    if args.archive and not (args.require_native and args.current_host):
        parser.error('--archive requires --require-native and --current-host')
    if args.comparison and args.current_host:
        parser.error('cannot label archived timings with the current host')
    host = None
    try:
        log = args.log.read_text()
        if args.comparison:
            evidence = json.loads(log)
            rows = replay_native(evidence, json.loads(args.comparison.read_text()))
            host = evidence['host']
        else:
            rows = measurements(log, args.require_native)
            if rows and args.current_host:
                host = host_report(sorted(os.sched_getaffinity(0)))
            if args.archive:
                evidence = native_evidence(log, os.environ.get('GITHUB_SHA'), host)
                with args.archive.open('x') as dest:
                    json.dump(evidence, dest, indent=2, allow_nan=False)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if not rows:
        return
    if host:
        print(f"QKV timings on {host['cpu_model']} with allowed CPUs {host['affinity']}.")
        print()
    print('| Threads | Median VNNI ns | Median AMX ns | Median paired AMX/VNNI | AMX faster |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    for threads, (vnni, amx, ratio, wins) in sorted(rows.items()):
        print(f'| {threads} | {vnni} | {amx} | {ratio:.4f} | {wins}/9 |')


if __name__ == '__main__':
    main()
