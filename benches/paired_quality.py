"""Validate two complete public quality reports for the same GGML weights."""
import json
import sys
from pathlib import Path


def compare(control, candidate):
    pairs = {f'{dtype}_ggml': f'{dtype}_integer' for dtype in ('q4_k', 'q5_k', 'q6_k', 'q8_0')}
    pairs['q4_ggml'] = 'q4_vnni'
    if control['variant'] not in pairs or pairs[control['variant']] != candidate['variant']:
        raise ValueError('expected matched F32 and dynamic Q8 activation reports, in order')
    for key in ('source_commit', 'artifact_sha256', 'reference_sha256', 'inventory',
                'test_executable_sha256', 'effective_isa', 'effective_threads', 'baseline', 'protocol'):
        if not control[key] or control[key] != candidate[key]:
            raise ValueError(f'paired quality runs differ or lack {key}')
    failed = []
    for row in (control, candidate):
        print(row['variant'], 'PIQA', row['actual']['correct'], row['actual']['token_normalized_correct'],
              'perplexity ratio', row['perplexity_ratio'], row['status'])
        if (row['artifact_verification_complete'] is not True or row['status'] != 'passed'
                or row['quality_status'] != 'passed' or row['failures']):
            failed.append(row['variant'])
    if failed:
        raise ValueError(f'quality or verification failed for {failed}')


def host_has_vnni(cpuinfo):
    # Linux spellings for the two runtime-dispatched dot-product paths.
    # Require a supported ISA on every CPU available to the runner.
    flags = [set(line.split(':', 1)[1].split()) for line in cpuinfo.splitlines()
             if line.partition(':')[0].strip() == 'flags' and ':' in line]
    return bool(flags) and all('avx2' in f and ('avx_vnni' in f or
                               {'avx512f', 'avx512vl', 'avx512_vnni'} <= f) for f in flags)


def main(args):
    if args == ['--check-host']:
        if not host_has_vnni(Path('/proc/cpuinfo').read_text()):
            raise SystemExit('::error title=Unsupported CPU::VNNI unavailable. No quality pair was measured.')
        return
    if len(args) != 2:
        raise SystemExit('expected control and candidate report paths')
    rows = []
    for label, name in zip(('F32 control', 'VNNI candidate'), args):
        if not Path(name).is_file():
            raise SystemExit(f'::error title=Incomplete evaluation::{label} report is missing. Check the scorer log.')
        rows.append(json.loads(Path(name).read_text()))
    compare(*rows)


if __name__ == '__main__':
    main(sys.argv[1:])
