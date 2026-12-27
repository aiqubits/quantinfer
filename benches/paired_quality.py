"""Validate two complete public quality reports for the same GGML weights."""
import json
import sys
from pathlib import Path


def compare(control, candidate):
    if (control['variant'], candidate['variant']) != ('q4_ggml', 'q4_vnni'):
        raise ValueError('expected F32 and dynamic Q8 activation reports, in order')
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


if __name__ == '__main__':
    compare(*(json.loads(Path(p).read_text()) for p in sys.argv[1:]))
