"""Accept GGUF transcoding with an address-space limit smaller than its input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import tempfile
import time

MIB = 1024 * 1024
LIMIT = 160 * MIB
TENSOR_BYTES = 32 * MIB


def string(value):
    value = value.encode()
    return struct.pack('<Q', len(value)) + value


def fixture(path):
    header = b'GGUF' + struct.pack('<IQQ', 3, 9, 1)
    header += string('general.architecture') + struct.pack('<I', 8) + string('fixture')
    for index in range(9):
        header += string(f'weight{index}') + struct.pack('<IQIQ', 1, TENSOR_BYTES // 4, 0, index * TENSOR_BYTES)
    header += bytes(-len(header) % 32)
    with path.open('wb') as file:
        file.write(header)
        for index in range(9):
            # Last tensor aliases the first logically; GGUF has distinct ranges.
            block = struct.pack('<f', float(index % 8 + 1)) * (MIB // 4)
            for _ in range(TENSOR_BYTES // MIB):
                file.write(block)
    return header


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def constrain():
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(command, log, expected_success=True):
    started = time.monotonic()
    with log.open('w') as output:
        result = subprocess.run([str(x) for x in command], stdout=output, stderr=subprocess.STDOUT,
                                preexec_fn=constrain, timeout=300)
    assert (result.returncode == 0) == expected_success, log.read_text()[-3000:]
    return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--converter', type=Path, required=True)
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    assert not args.report.exists(), 'retain earlier reports'
    logs = args.report.with_suffix('.logs')
    logs.mkdir(parents=True, exist_ok=False)
    report = {'source_commit': os.environ.get('GITHUB_SHA'), 'passed': False,
              'address_space_limit_bytes': LIMIT, 'largest_tensor_bytes': TENSOR_BYTES,
              'fixture': 'nine 32 MiB F32 tensors; final tensor duplicates first',
              'converter_sha256': digest(args.converter), 'cli_sha256': digest(args.cli),
              'driver_sha256': digest(Path(__file__)), 'records': []}
    try:
        with tempfile.TemporaryDirectory(prefix='gguf-streaming-') as directory:
            root = Path(directory)
            source = root / 'source.gguf'
            header = fixture(source)
            report.update(source_bytes=source.stat().st_size, source_sha256=digest(source))
            assert source.stat().st_size > LIMIT
            for profile in ('single', 'package'):
                for codec in ('none', 'zstd', 'lz4'):
                    name = f'{profile}-{codec}'
                    output = root / name
                    options = ['--qif-profile', profile, '--qif-codec', codec]
                    if profile == 'package':
                        options += ['--max-shard-bytes', str(16 * MIB)]
                    seconds = run([args.converter, 'from-gguf', '--input', source, '--output', output,
                                   '--model-id', 'bounded-gguf', *options], logs / f'{name}.log')
                    run([args.cli, 'verify', '--input', output, '--json'], logs / f'{name}-verify.json')
                    files = [output] if output.is_file() else sorted(p for p in output.iterdir() if p.is_file())
                    report['records'].append({'profile': profile, 'codec': codec, 'seconds': seconds,
                        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files}})
                    print(f'bounded_gguf_ok={name}', flush=True)
            for problem in ('truncated', 'nonfinite'):
                bad = root / f'{problem}.gguf'
                with bad.open('wb') as file:
                    file.write(header)
                    if problem == 'nonfinite':
                        file.write(struct.pack('<f', float('nan')))
                    file.truncate(source.stat().st_size - (problem == 'truncated'))
                for profile in ('single', 'package'):
                    output = root / f'rejected-{problem}-{profile}'
                    run([args.converter, 'from-gguf', '--input', bad, '--output', output,
                         '--qif-profile', profile], logs / f'rejected-{problem}-{profile}.log', False)
                    assert not output.exists(), 'failed input published an artifact'
            report['failed_inputs_published_nothing'] = True
            report['passed'] = True
    finally:
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
