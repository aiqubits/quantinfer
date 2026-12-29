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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--require-native', action='store_true')
    parser.add_argument('--current-host', action='store_true',
                        help='include host metadata only when measuring on this machine')
    args = parser.parse_args()
    try:
        rows = measurements(args.log.read_text(), args.require_native)
    except ValueError as exc:
        parser.error(str(exc))
    if not rows:
        return
    if args.current_host:
        host = host_report(sorted(os.sched_getaffinity(0)))
        print(f"QKV timings on {host['cpu_model']} with allowed CPUs {host['affinity']}.")
        print()
    print('| Threads | Median VNNI ns | Median AMX ns | Median paired AMX/VNNI | AMX faster |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    for threads, (vnni, amx, ratio, wins) in sorted(rows.items()):
        print(f'| {threads} | {vnni} | {amx} | {ratio:.4f} | {wins}/9 |')


if __name__ == '__main__':
    main()
