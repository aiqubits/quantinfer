"""Diagnostic observations around one serial, waited-for Linux child process.

RUSAGE_CHILDREN deltas include the child's threads and waited-for descendants.
They require the caller not to wait for other children concurrently. Cgroup
counters cover shared groups, not just this child; neither source attributes a
delay to an individual model phase or proves why a timing gate failed.
"""
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import subprocess
import time


RESOURCE_FIELDS = {
    'user_seconds': 'ru_utime', 'system_seconds': 'ru_stime',
    'minor_page_faults': 'ru_minflt', 'major_page_faults': 'ru_majflt',
    'voluntary_context_switches': 'ru_nvcsw',
    'involuntary_context_switches': 'ru_nivcsw',
}


def cgroup_snapshot(membership_file=Path('/proc/self/cgroup'),
                    mountinfo_file=Path('/proc/self/mountinfo')):
    """Read the current cgroup-v2 group and every visible ancestor's CPU data."""
    def unescape(value):
        return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)

    try:
        membership = next(line.split(':', 2)[2] for line in membership_file.read_text().splitlines()
                          if line.startswith('0::'))
        member = PurePosixPath(membership)
        if not member.is_absolute() or '..' in member.parts:
            raise ValueError('invalid cgroup membership path')
        mounts = []
        for line in mountinfo_file.read_text().splitlines():
            fields, separator, filesystem = line.partition(' - ')
            if not separator or filesystem.split()[0] != 'cgroup2':
                continue
            fields = fields.split()
            root = PurePosixPath(unescape(fields[3]))
            if member.is_relative_to(root):
                mounts.append((len(root.parts), root, Path(unescape(fields[4]))))
        if not mounts:
            raise ValueError('no cgroup-v2 mount covers this membership')
        _, root, mount = min(mounts, key=lambda item: item[0])
        directory = mount / member.relative_to(root)
        groups = []
        for path in [directory, *directory.parents]:
            if not path.is_relative_to(mount):
                break
            group = {'directory': str(path), 'errors': {}}
            for filename in ('cpu.max', 'cpu.stat', 'cpu.pressure'):
                try:
                    value = (path / filename).read_text().strip()
                    if filename == 'cpu.stat':
                        values = [line.split() for line in value.splitlines()]
                        value = {key: int(count) for key, count in values}
                        if not value or len(value) != len(values) or any(count < 0 for count in value.values()):
                            raise ValueError('missing, duplicated or negative CPU counter')
                    group[filename] = value
                except (OSError, ValueError) as error:
                    group[filename] = None
                    group['errors'][filename] = str(error)
            groups.append(group)
        return {'status': 'observed', 'membership': membership, 'mount_root': str(root),
                'mount_point': str(mount), 'groups': groups}
    except (OSError, ValueError, StopIteration, IndexError) as error:
        return {'status': 'unavailable', 'error': str(error) or 'no cgroup-v2 membership'}


def cgroup_deltas(before, after):
    """Never subtract counters from different groups, quotas, or reset counters."""
    identity = ('membership', 'mount_root', 'mount_point')
    if (before['status'] != 'observed' or after['status'] != 'observed'
            or any(before[k] != after[k] for k in identity)):
        return {'status': 'unavailable', 'reason': 'cgroup unavailable or identity changed'}
    previous = {g['directory']: g for g in before['groups']}
    if set(previous) != {g['directory'] for g in after['groups']}:
        return {'status': 'unavailable', 'reason': 'visible cgroup ancestry changed'}
    groups = []
    for group in after['groups']:
        old = previous[group['directory']]
        entry = {'directory': group['directory'], 'cpu.stat': None}
        first, last = old['cpu.stat'], group['cpu.stat']
        if old['cpu.max'] != group['cpu.max']:
            entry['reason'] = 'CPU quota changed'
        elif first is None or last is None or first.keys() != last.keys():
            entry['reason'] = 'CPU counters unavailable or fields changed'
        elif any(last[key] < first[key] for key in first):
            entry['reason'] = 'CPU counters moved backwards'
        else:
            entry['cpu.stat'] = {key: last[key] - first[key] for key in first}
        groups.append(entry)
    return {'status': 'observed', 'groups': groups}


def run_profiled(command, *, stdout, cpus, report_path, binding, timeout):
    """Run the unchanged child command; retain observations even when it fails."""
    control_before = cgroup_snapshot()
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    outcome, returncode = 'spawn_error', None
    try:
        child = subprocess.run(command, stdout=stdout, stderr=subprocess.STDOUT, check=True,
                               timeout=timeout, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        outcome, returncode = 'success', child.returncode
    except subprocess.CalledProcessError as error:
        outcome, returncode = 'nonzero_exit', error.returncode
        raise
    except subprocess.TimeoutExpired:
        outcome = 'timeout'
        raise
    finally:
        wall = time.monotonic() - started
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        control_after = cgroup_snapshot()
        usage = {key: getattr(usage_after, field) - getattr(usage_before, field)
                 for key, field in RESOURCE_FIELDS.items()}
        report = {'schema_version': 1, 'binding': binding, 'command': command,
                  'affinity': cpus, 'timeout_seconds': timeout,
                  'outcome': outcome, 'returncode': returncode, 'wall_seconds': wall,
                  'child_resources': usage,
                  'cgroup_before': control_before, 'cgroup_after': control_after,
                  'cgroup_delta': cgroup_deltas(control_before, control_after)}
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
