"""Additional Q4_0 2K gate against an explicit baseline commit."""
import argparse
import json
from pathlib import Path
import re

from llama_compare import verify_attention, verify_dispatch, verify_tied_head
from workload import digest, execution_identity, gqa_dispatch, sample_pair
from workload_matrix import MatrixFailure, ROOT, check_case, read, replay_selection, require

MAX_TTFT_RATIO = 0.85
ORDERED_REFERENCE = '9d102ac3647559efe64046bd2f42ccf98dd28b65'
EXP_REFERENCE = '2e2af4fb2f73b54347dbce4726d45f150da14758'
FORCED_ISAS = {'ordered-exp-avx2': 'Avx2', 'ordered-exp-avx512': 'Avx512'}
EXP_MODES = ('ordered-exp', *FORCED_ISAS)
ORDERED_MODES = ('ordered', *EXP_MODES)
GGUF_MODES = ('ggml', *ORDERED_MODES)
MODES = ('q4', *GGUF_MODES, 'gqa', 'decode', 'gemv', 'head')
HEAD_REFERENCE = 'c72526ac0942e4b6d9f1ab4872830ed4ad485c67'
GEMV_REFERENCE = '5765666ac8f94bbd074995e09778b8ca312b4eec'
DECODE_REFERENCE = 'a121420058a7597aea5c0227adb3ad761f3b6bd8'
GGML_REFERENCE = '968f70f9edbbf11764a4f5ef9ad5dcb216e6e032'
GGML_LABEL = 'q4_0-gguf-none'
LABEL = 'q4_0-single-none'
LONG = LABEL + '-2048-t2'
GQA_REFERENCE = 'e7ca0a231e3f25e2d153a07797fdf984907f1a88'


def check_mode(mode, reference):
    require(mode in MODES, 'unknown prefill comparison')
    if mode in EXP_MODES:
        require(reference == EXP_REFERENCE, f'Ordered exp requires the pre-SwiGLU baseline {EXP_REFERENCE}')
    if mode == 'ordered':
        require(reference == ORDERED_REFERENCE, f'Ordered GQA requires the pre-inline baseline {ORDERED_REFERENCE}')
    if mode == 'ggml':
        require(reference == GGML_REFERENCE, f'GGML requires the pre-lookup baseline {GGML_REFERENCE}')
    if mode == 'head':
        require(reference == HEAD_REFERENCE, f'Head requires the pre-panel baseline {HEAD_REFERENCE}')
    if mode == 'gemv':
        require(reference == GEMV_REFERENCE, f'GEMV requires the decode baseline {GEMV_REFERENCE}')
    if mode == 'decode':
        require(reference == DECODE_REFERENCE, f'Decode requires the post-GQA baseline {DECODE_REFERENCE}')
    if mode == 'gqa':
        require(reference == GQA_REFERENCE, f'GQA requires the post-Q4 baseline {GQA_REFERENCE}')


def check_build(directory, summary):
    """Bind every timed CLI to the same build, including warmups checked by replay_selection."""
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


def check_dispatch(case, mode, decode_tokens=8):
    # Per layer Q/K/V/O and gate/up/down have 12,288 output channels.
    expected = {'kernel': 'q4_0_native_packed_4x32', 'rows': 4, 'columns': 32,
                'tiles': len(case['case']['tokens']) // 4 * 28 * (12288 // 32)}
    first = case['raw'][0]['cpu_execution']
    for row in case['raw']:
        cpu = row['cpu_execution']
        require(cpu['effective_isa'] in ('Avx2', 'Avx512'), 'expected x86 SIMD')
        if mode in GGUF_MODES:
            require(execution_identity(cpu) == execution_identity(first)
                    and cpu['matmul_dispatch'] == first['matmul_dispatch'],
                    'GGML comparison changed CPU or matrix dispatch')
            require('packed_q4_prefill' not in cpu and 'packed_q4_decode' not in cpu,
                    'unexpected native Q4 dispatch on GGUF')
            # GGML_REFERENCE predates grouped decode. Only the current
            # binary must report grouped rows in the eligible window.
            n = len(case['case']['tokens'])
            if forced := FORCED_ISAS.get(mode):
                require(cpu['requested_isa'] == cpu['effective_isa'] == forced,
                        f'forced pair requires requested and effective {forced.upper()}')
            narrow = mode in EXP_MODES and cpu['effective_isa'] == 'Avx2'
            reference = row['label'].startswith('reference-')
            verify_dispatch(cpu, 'q4_0', 'strict', n, decode_tokens, require_avx2=narrow,
                            require_avx512=mode in ORDERED_MODES and not narrow,
                            pre_grouped_reference=mode == 'ggml' and reference, pre_kv_reference=reference)
            if mode in ORDERED_MODES:
                verify_attention(cpu, n, decode_tokens, case['case']['threads'], online=False,
                                 kv_only=not reference, pre_short_wide_reference=reference)
            continue
        current = row['label'].startswith('current-')
        if current or mode in ('gqa', 'decode', 'gemv', 'head'):
            require(cpu.get('packed_q4_prefill') == expected, 'missing or wrong SIMD tile count')
        if mode in ('gemv', 'head'):
            if current or mode == 'head':
                require(cpu.get('packed_q4_decode') == dict(kernel='q4_0_gemv', isa=cpu['effective_isa'],
                                                           calls=28 * 7 * decode_tokens),
                        'missing or wrong Q4 GEMV dispatch')
                if current and (mode == 'head' or 'tied_bf16_bytes' in cpu):
                    require(cpu.get('tied_bf16_bytes') == 151936 * 1024 * 2
                            and 'shared_f32_decode' not in cpu, 'wrong tied BF16 storage or fallback')
                    for phase, calls in [('prefill', 1), ('decode', decode_tokens)]:
                        require(cpu.get('tied_bf16_' + phase) == dict(kernel='tied_bf16_128',
                                isa=cpu['effective_isa'], calls=calls), 'wrong tied head dispatch')
                else:
                    require(cpu.get('shared_f32_decode') == dict(kernel='shared_f32_gemv', isa='Avx2',
                                                                calls=decode_tokens)
                            and not any(key.startswith('tied_bf16_') for key in cpu),
                            'missing or wrong shared GEMV dispatch')
            else:
                require('packed_q4_decode' not in cpu and 'shared_f32_decode' not in cpu
                        and not any(key.startswith('tied_bf16_') for key in cpu),
                        'unexpected GEMV dispatch on reference')
        if mode in ('decode', 'gemv', 'head'):
            if current or mode in ('gemv', 'head'):
                require(cpu.get('gqa_decode') == {'kernel': 'gqa_1x2', 'isa': cpu['effective_isa'],
                                                  'query_rows': 28 * decode_tokens, 'calls': 28 * decode_tokens},
                        'missing or wrong decode dispatch')
            else:
                require('gqa_decode' not in cpu, 'unexpected decode dispatch on reference')
        if mode in ('gqa', 'decode', 'gemv', 'head'):
            require(execution_identity(cpu) == execution_identity(first)
                    and cpu['matmul_dispatch'] == first['matmul_dispatch'],
                    'GQA comparison changed CPU or matrix dispatch')
            n = len(case['case']['tokens'])
            narrow = wide = 0
            if current:
                dispatch = gqa_dispatch(cpu['effective_isa'], n, 128, decode_tokens, cpu['effective_threads'])
                wide = dispatch.get('gqa_prefill_wide', {}).get('query_rows', 0)
                narrow = dispatch.get('gqa_prefill', {}).get('query_rows', 0)
            elif mode == 'head':
                # Frozen head references used 8x2 only on full chunks.
                wide = n // 128 * 128 * 28 if cpu['effective_isa'] == 'Avx512' else 0
                narrow = n // 4 * 4 * 28 - wide
            elif mode in ('decode', 'gemv') and n == 2048:
                # Frozen references borrowed output space for scores.
                narrow = (6 * 124 + 8 * 120) * 28
            for key, kernel, isa, rows in [('gqa_prefill', 'gqa_4x2', 'Avx2', narrow),
                                           ('gqa_prefill_wide', 'gqa_8x2', 'Avx512', wide)]:
                if rows:
                    require(cpu.get(key) == dict(kernel=kernel, isa=isa, query_rows=rows),
                            'missing or wrong GQA dispatch')
                else:
                    require(key not in cpu, 'unexpected GQA dispatch on reference or short input')


def check_states(entry, reference, current):
    require(reference == current, 'Q4 model state differs')
    require(current['artifact_sha256'] == entry['files'][0]['sha256'], 'Q4 artifact digest differs')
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


def decode_gate(row, mode):
    ratios = row['ratios']
    long = row['name'].startswith(LONG)
    goal = (1.20 if long else 0.95) if mode == 'decode' else (0.95 if long else 1.15)
    require(ratios['profile_decode_tokens_per_sec'] >= goal, f"{row['name']} decode ratio below {goal}")
    for metric in ('ttft_ms', 'peak_rss_kib'):
        require(ratios[metric] <= 1.05, f"{row['name']} regressed {metric}")


def steady_pair(directory, current, reference):
    entry = read(directory / 'summary.json')['artifacts'][0]
    long = next(c for c in entry['cases'] if c['case']['name'] == LONG)
    case = dict(long['case'], name=LONG + '-steady')
    import os
    result = sample_pair(current=current, reference=reference, model=directory / 'temporary-model',
                         case=case, cpus=sorted(os.sched_getaffinity(0)),
                         directory=directory / case['name'], decode_tokens=128)
    (directory / 'steady.json').write_text(json.dumps({'case': case, **result}, indent=2))


def check_exp_scan(directory, host, entry):
    # AVX-512 hosts may also use the narrow attention path for short inputs.
    scan = directory.parent / 'exp-scan.log'
    require(scan.is_file(), 'missing ordered expf scan')
    lines = scan.read_text().splitlines()
    libc = host.get('glibc')
    require(isinstance(libc, str) and re.fullmatch(r'glibc 2\.(3[1-9]|4[0-4])', libc)
            and f'Checking ordered expf with {libc}' in lines, 'expf scan libc differs')
    isas = {raw['cpu_execution']['effective_isa'] for case in entry['cases'] for raw in case['raw']}
    require(isas in ({'Avx2'}, {'Avx512'}), 'ordered exp requires a fixed x86 ISA')
    names = ['scan_avx2_exp_inputs']
    if 'Avx512' in isas:
        names.append('scan_ordered_exp_inputs')
    for name in names:
        require(f'test ordered_exp::tests::{name} ... ok' in lines, f'missing successful {name}')
    return digest(scan)


class TtftGateFailure(ValueError):
    """A fully replayed pair missed its target. Preserve its measured ratios."""

    def __init__(self, report):
        self.report = report
        super().__init__(f"2K TTFT ratio {report['ttft_ratio']} exceeds {report['maximum_ratio']}")


def verify(directory, current, reference, mode='q4'):
    check_mode(mode, reference)
    path = directory / 'summary.json'
    require(current != reference and all(re.fullmatch('[0-9a-f]{40}', sha)
                                         for sha in (current, reference)), 'invalid commit pair')
    label = GGML_LABEL if mode in GGUF_MODES else LABEL
    report = replay_selection(path, 'q4-prefill', [label], current, reference)
    require(len(report['host']['affinity']) == 2, 'expected two physical cores')
    summary = read(path)
    forced = FORCED_ISAS.get(mode)
    for isa in FORCED_ISAS.values():
        require(summary.get(isa.lower() + '_only', False) is (isa == forced),
                f'{isa.upper()} selection differs from pair mode')
    check_build(directory, summary)
    entry = summary['artifacts'][0]
    probes = [directory / f'{name}-state.json' for name in ('reference', 'current')]
    if mode in EXP_MODES:
        report['exp_scan_sha256'] = check_exp_scan(directory, report['host'], entry)
    for case, row in zip(entry['cases'], report['cases'], strict=True):
        # Only follow paths authenticated by replay_selection, including warmups.
        if 'error' in row:
            continue
        check_dispatch(case, mode)
        if mode in ORDERED_MODES:
            for raw in case['raw']:
                folder = directory / case['case']['name']
                command = read(folder / raw['process_report']).get('command', [])
                require(isinstance(command, list) and all(isinstance(arg, str) for arg in command),
                        'malformed paired command')
                flags = [arg for arg in command if arg.partition('=')[0] == '--cpu-isa']
                if forced:
                    require(flags == ['--cpu-isa'] and command[-2:] == ['--cpu-isa', forced.lower()],
                            f'missing or conflicting {forced.upper()} command')
                else:
                    require(not flags, 'automatic pair forced a CPU ISA')
                profile = read(folder / raw['report'])
                verify_tied_head(profile['metrics'], 8)
    check_states(entry, *map(read, probes))
    if not report['passed']:
        # A stable long run never waives a failure on any other shape.
        raise MatrixFailure([{**report, 'mode': mode, 'base': reference, 'candidate': current,
                              'probe_sha256': {p.name: digest(p) for p in probes}}])
    ratio = next(row['ratios']['ttft_ms'] for row in report['cases'] if row['name'] == label + '-2048-t2')
    if mode in ('decode', 'gemv', 'head'):
        long = next(c for c in entry['cases'] if c['case']['name'] == LONG)
        steady = read(directory / 'steady.json')
        require(steady['cli_sha256'] == long['cli_sha256'], 'steady pair changed CLI')
        expected = dict(long['case'], name=LONG + '-steady')
        steady_row = check_case(directory, entry, steady, expected, cpus=report['host']['affinity'], decode_tokens=128)
        check_dispatch(steady, mode, 128)
        require(steady['tokens'][:8] == long['tokens'], 'steady decode prefix differs')
        report['cases'].append(steady_row)
        for row in report['cases']:
            decode_gate(row, mode)
        return {**report, 'mode': mode, 'base': reference, 'candidate': current,
                'minimum_target_ratio': 1.20 if mode == 'decode' else 1.15, 'passed': True}
    result = {**report, 'mode': mode, 'base': reference, 'candidate': current, 'ttft_ratio': ratio,
              'maximum_ratio': MAX_TTFT_RATIO, 'probe_sha256': {p.name: digest(p) for p in probes},
              'passed': ratio <= MAX_TTFT_RATIO}
    if not result['passed']:
        raise TtftGateFailure(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--mode', choices=MODES, default='q4')
    parser.add_argument('--current', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--steady-clis', nargs=2, type=Path)
    args = parser.parse_args()
    if args.steady_clis:
        check_mode(args.mode, args.reference)
        require(args.mode in ('decode', 'gemv', 'head'), 'expected a decode workload')
        steady_pair(args.directory, *args.steady_clis)
    try:
        result = verify(args.directory, args.current, args.reference, args.mode)
    except MatrixFailure as failure:
        print(json.dumps(failure.shards[0], indent=2, allow_nan=False))
        raise SystemExit(str(failure)) from failure
    except TtftGateFailure as failure:
        print(json.dumps(failure.report, indent=2, allow_nan=False))
        raise SystemExit(str(failure)) from failure
    print(json.dumps(result, indent=2, allow_nan=False))
