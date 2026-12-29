"""Run the frozen Qwen3-0.6B compact KV RSS/performance and English EOS gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import traceback

from kv_storage import check_isa, compare

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'tests/fixtures/qwen3-kv/protocol.json'
EOS_OVERRIDE = 151935


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', choices=('f16', 'q8_0'), default='f16')
    parser.add_argument('--cpu-isa', choices=('auto', 'avx2', 'avx512'), default='auto')
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--commit', default=os.environ.get('GITHUB_SHA'))
    args = parser.parse_args()
    if platform.machine().lower() not in ('x86_64', 'amd64') or not hasattr(os, 'sched_setaffinity'):
        parser.error('this acceptance profile requires x86_64 Linux')
    if not re.fullmatch('[0-9a-f]{40}', args.commit or ''):
        parser.error('provide the full source --commit or GITHUB_SHA')
    if args.output.exists():
        parser.error('output directory must be new; retain previous samples')
    args.output.mkdir(parents=True)
    args.cli, args.model = args.cli.resolve(), args.model.resolve()
    candidate = args.storage
    cpu_isa = None if args.cpu_isa == 'auto' else args.cpu_isa
    protocol_path = PROTOCOL if candidate == 'f16' else PROTOCOL.with_name('q8_0.json')
    protocol = json.loads(protocol_path.read_text())
    require(protocol['kv_storage'] == ['f32', candidate], 'storage and protocol disagree')
    reference = json.loads(args.reference.read_text())
    require(reference['source_revision'] == protocol['source_revision'], 'wrong checkpoint revision')
    cases = {case['name']: case for case in reference['cases']}
    prompt = cases['long_prefill']['prompt_tokens']
    require(len(prompt) == protocol['long_prompt_tokens'], 'wrong long input length')
    affinity = [min(os.sched_getaffinity(0))]
    report = {'passed': False, 'source_commit': args.commit, 'protocol': protocol,
              'protocol_sha256': digest(protocol_path), 'driver_sha256': digest(Path(__file__)),
              'comparison_sha256': digest(Path(__file__).with_name('kv_storage.py')),
              'cli_sha256': digest(args.cli), 'artifact_sha256': digest(args.model),
              'reference_sha256': digest(args.reference), 'platform': platform.platform(),
              'cpu_affinity': affinity, 'cpu_isa': args.cpu_isa, 'paired_eos_override': EOS_OVERRIDE,
              'cache_state': 'one recorded process warmup per storage; no exclusive-host/frequency guarantee',
              'raw_samples': [], 'measured': {'f32': [], candidate: []}}
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        report['cpu_model'] = next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                                    if line.startswith('model name')), None)

    def run(dtype, label, tokens, count, eos):
        profile = args.output / f'{label}.json'
        command = [str(args.cli), 'generate', '--backend', 'cpu', '--input', str(args.model),
                   '--tokens', ','.join(map(str, tokens)), '--max-new-tokens', str(count),
                   '--max-sequence-length', str(len(tokens) + count), '--eos-token-id', str(eos),
                   '--prefill-chunk-size', str(protocol['prefill_chunk_tokens']),
                   '--threads', str(protocol['paired_measurements']['threads']),
                   '--kv-cache-dtype', dtype, '--profile-report', str(profile)]
        if cpu_isa:
            command.extend(['--cpu-isa', cpu_isa])
        result = subprocess.run(command, capture_output=True, text=True, timeout=600,
                                preexec_fn=lambda: os.sched_setaffinity(0, affinity))
        (args.output / f'{label}.log').write_text(result.stdout + result.stderr)
        require(result.returncode == 0, result.stderr)
        generated = [json.loads(line.partition('=')[2]) for line in result.stdout.splitlines()
                     if line.startswith('generated_tokens=')]
        require(len(generated) == 1, 'missing or duplicate generated token record')
        sample = {'label': label, 'storage': dtype, 'tokens': generated[0],
                  'metrics': json.loads(profile.read_text())['metrics']}
        report['raw_samples'].append(sample)
        check_isa(sample['metrics']['cpu_execution'], cpu_isa)
        return sample

    try:
        english = cases['english']
        expected = [step['next_token'] for step in english['steps']]
        require(expected[-1] == 151645, 'reference English EOS must match the pinned model')
        eos = run(candidate, 'english-eos', english['prompt_tokens'], 8, 151645)
        require(eos['tokens'] == expected, f'{candidate} English generation/EOS differs from the independent reference')
        report['english_eos_passed'] = True
        settings = protocol['paired_measurements']
        require(settings['warmup_pairs'] == 1 and settings['measured_alternating_pairs'] == 3, 'unsupported sample protocol')
        for pair in range(4):
            for dtype in (('f32', candidate) if pair % 2 == 0 else (candidate, 'f32')):
                label = f'{dtype}-warmup' if pair == 0 else f'{dtype}-{pair}'
                sample = run(dtype, label, prompt, settings['decode_tokens'], EOS_OVERRIDE)
                require(len(sample['tokens']) == settings['decode_tokens'], 'incomplete fixed decode workload')
                if pair:
                    report['measured'][dtype].append(sample)
                print(f'kv_sample_complete={label}', flush=True)
        report['comparison'] = compare(report['measured'], protocol, cpu_isa=cpu_isa)
        require(digest(args.cli) == report['cli_sha256'] and digest(args.model) == report['artifact_sha256'], 'binary/model changed during measurement')
        report['passed'] = report['comparison']['passed']
        require(report['passed'], str(report['comparison']['failures']))
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
