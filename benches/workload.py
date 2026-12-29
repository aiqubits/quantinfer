"""Linux CPU workload sampling and fixed regression gates (no model dependencies)."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

from process_telemetry import run_profiled

LATENCY_LIMIT = 1.35
THROUGHPUT_MINIMUM = 0.70
RSS_LIMIT = 1.10
SAMPLE_SPREAD_LIMIT = 1.25
TIMINGS = ("model_load_ms", "prefill_ms", "ttft_ms", "profile_decode_ms",
           "profile_decode_tokens_per_sec")
MEMORY = ("peak_rss_kib", "resident_rss_kib_after_load", "kv_cache_allocated_bytes",
          "workspace_allocated_bytes")


def grouped_gqa_rows(prompt, decoded, workers):
    """Qwen3-0.6B x86 F32 decode. Profiled generation commits the last token too."""
    if workers > 2:
        return 0
    # A decode window can cross either edge of the grouped implementation.
    first = max(1024, prompt + 1)
    last = min(32768, prompt + decoded)
    return 28 * max(0, last - first + 1)


def gqa_dispatch(isa, prompt, chunk, decoded, workers, *, storage='f32', online=False, kv_only=False,
                 pre_short_wide_reference=False):
    """Derive the Qwen3-0.6B CLI's complete SIMD query tiles and decode calls."""
    if isa not in ('Avx2', 'Avx512') or min(prompt, chunk, decoded, workers) < 1:
        raise ValueError('expected an x86 SIMD workload with positive dimensions')
    if storage not in ('f32', 'f16', 'q8_0') or (online and storage != 'f32'):
        raise ValueError('unsupported attention storage')
    if kv_only and (online or storage != 'f32'):
        raise ValueError('cache-only final layer requires ordered F32 attention')
    dispatch = {}
    narrow = wide = streamed = 0
    for start in range(0, prompt, chunk):
        n = min(chunk, prompt - start)
        end = start + n
        # In the final layer, intermediate chunks append K/V only. The last
        # chunk uses the one-query decoder, outside the prefill tile counts.
        layers = 27 if kv_only and n > 1 and (start + n < prompt or workers <= 2) else 28
        if online:
            streamed += n // 8 * 8
        elif (not pre_short_wide_reference and isa == 'Avx512' and storage == 'f32'
              and ((n >= 16 and end < 128) or
                   (32 <= n <= 128 and (end <= 256 or (n >= 64 and end <= 2048))))):
            wide += n // 8 * 8 * layers
            narrow += n % 8 // 4 * 4 * layers
        elif (isa == 'Avx512' and n >= 32 and n % 8 == 0
              and (storage != 'f32' or (n <= 128 and start + n >= 128))):
            wide += n * layers
        else:
            # Short ordered F32 chunks borrow their output suffix for scores
            # (8 lanes per visible key, 2048 floats per query). Single-row
            # suffixes are neither complete tiles nor generation steps.
            tiled = n
            if storage == 'f32' and n < 16 and end <= 2048:
                tiled = 0 if end <= 256 else max(0, n - (end + 255) // 256)
            narrow += tiled // 4 * 4 * layers
    if narrow:
        dispatch['gqa_prefill'] = dict(kernel='gqa_4x2', isa='Avx2', query_rows=narrow)
    if wide:
        dispatch['gqa_prefill_wide'] = dict(kernel='gqa_8x2', isa='Avx512', query_rows=wide)
    if streamed:
        kernel = 'gqa_online_4x2' if isa == 'Avx2' else 'gqa_online_8x2'
        dispatch['gqa_online'] = dict(kernel=kernel, isa=isa, query_rows=streamed * 28)
    grouped = grouped_gqa_rows(prompt, decoded, workers)
    if storage == 'f32' and grouped:
        dispatch['grouped_gqa_rows'] = grouped
    calls = decoded * 28
    dispatch['gqa_decode'] = dict(kernel='gqa_1x2', isa=isa, calls=calls, query_rows=calls)
    return dispatch


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(path):
    path = Path(path)
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    return [{"path": str(file.relative_to(path)) if path.is_dir() else path.name,
             "bytes": file.stat().st_size, "sha256": digest(file)}
            for file in files if file.is_file()]


def cpu_location(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    package = int((root / "topology/physical_package_id").read_text())
    core = int((root / "topology/core_id").read_text())
    nodes = sorted(root.glob("node[0-9]*"))
    node = nodes[0].name if nodes else "unknown"
    return dict(cpu=cpu, package=package, core=core, node=node)


def physical_cpus():
    """One allowed hardware thread per core, on a single package and NUMA node."""
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        location = cpu_location(cpu)
        group = location["package"], location["node"]
        groups.setdefault(group, {}).setdefault(location["core"], cpu)
    cores = max(groups.values(), key=len)
    return sorted(cores.values())[:4]


def host_glibc():
    """Report the host libc without inferring kernel use from the OS image."""
    try:
        return os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        return None


def host_report(cpus):
    def optional(path):
        path = Path(path)
        return path.read_text().strip() if path.exists() else None
    return {"kernel": os.uname().release, "architecture": os.uname().machine,
            "glibc": host_glibc(),
            "cpu_model": next(line.split(":", 1)[1].strip()
                              for line in Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name")),
            "affinity": cpus, "loadavg": list(os.getloadavg()),
            "cgroup_cpu_max": optional("/sys/fs/cgroup/cpu.max"),
            "cpus": [{"cpu": cpu, **{key: optional(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/{key}")
                                      for key in ("scaling_governor", "scaling_min_freq", "scaling_max_freq")}}
                     for cpu in cpus]}


def cpu_counters(cpus):
    lines = Path("/proc/stat").read_text().splitlines()
    selected = {f"cpu{cpu}" for cpu in cpus}
    result = {parts[0]: [int(v) for v in parts[1:9]]
              for line in lines if (parts := line.split())[0] in selected}
    if not selected or result.keys() != selected:
        raise ValueError("missing CPU counters for the selected affinity")
    return result


def steal_fraction(before, after, cpus=None):
    """Recompute Linux steal from user through steal, excluding duplicate guest ticks."""
    if (not isinstance(before, dict) or not isinstance(after, dict)
            or not before or before.keys() != after.keys()):
        raise ValueError("missing or inconsistent CPU counters")
    if cpus is not None and (len(cpus) != len(before)
                             or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
                             or before.keys() != {f"cpu{cpu}" for cpu in cpus}):
        raise ValueError("CPU counters disagree with affinity")
    total = steal = 0
    for cpu in before:
        for values in (before[cpu], after[cpu]):
            if (not isinstance(values, list) or len(values) != 8
                    or any(type(value) is not int or value < 0 for value in values)):
                raise ValueError("invalid CPU counters")
        delta = [b - a for a, b in zip(before[cpu], after[cpu])]
        if any(value < 0 for value in delta) or not sum(delta):
            raise ValueError("CPU counters moved backwards or did not advance")
        total += sum(delta)
        steal += delta[7]
    return steal / total


def generated_tokens(text):
    matches = re.findall(r"^generated_tokens=(\[[0-9, ]*\])$", text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("expected exactly one generated_tokens field")
    return json.loads(matches[0])


def execution_identity(execution):
    """The selected CPU configuration; individual kernels may change across revisions."""
    if not isinstance(execution, dict):
        raise ValueError("missing CPU execution identity")
    for key in ("requested_isa", "effective_isa"):
        if execution.get(key) not in ("Scalar", "Avx2", "Avx512", "Neon"):
            raise ValueError(f"missing or invalid CPU execution {key}")
    for key in ("requested_threads", "effective_threads"):
        if type(execution.get(key)) is not int or execution[key] < 1:
            raise ValueError(f"missing or invalid CPU execution {key}")
    return {key: execution[key] for key in
            ("requested_isa", "effective_isa", "requested_threads", "effective_threads")}


def validate_sample(report, tokens, case, cli_hash, artifact_hash, digest_scope, *, decode_tokens=8):
    if report["cli_sha256"] != cli_hash or report["artifact_sha256"] != artifact_hash:
        raise ValueError("CLI or artifact identity differs from the fixed inputs")
    if report["artifact_digest_scope"] != digest_scope:
        raise ValueError("artifact digest scope differs")
    metrics = report["metrics"]
    execution = metrics["cpu_execution"]
    execution_identity(execution)
    if execution["requested_threads"] != case["threads"] or execution["effective_threads"] != case["threads"]:
        raise ValueError("requested/effective thread count differs from the workload")
    if not execution["matmul_dispatch"]:
        raise ValueError("missing actual matrix dispatch")
    if metrics["decode_tokens"] != decode_tokens or len(tokens) != decode_tokens or 151935 in tokens:
        raise ValueError("fixed decode workload must generate the requested non-override-EOS tokens")
    if metrics["max_sequence_length"] != len(case["tokens"]) + decode_tokens + 8:
        raise ValueError("context length differs from the workload")
    if metrics["prefill_chunk_size"] != min(128, len(case["tokens"])):
        raise ValueError("prefill chunk size differs from the workload")
    for key in (*TIMINGS, *MEMORY, "kv_cache_bytes", "kv_cache_capacity_bytes"):
        value = metrics[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (key not in MEMORY and value == 0):
            raise ValueError(f"invalid metric {key}")
    for key in ("peak_rss_kib", "resident_rss_kib_after_load", "kv_cache_allocated_bytes"):
        if metrics[key] <= 0:
            raise ValueError(f"missing positive measurement {key}")
    return {"metrics": metrics, "tokens": tokens}


def compare(samples):
    """Keep every sample, check stability before comparing three-sample medians."""
    failures, medians, identities = [], {}, {}
    expected_tokens = samples["reference"][0]["tokens"]
    for kind in ("reference", "current"):
        rows = samples[kind]
        if len(rows) != 3:
            raise ValueError("three measured samples per executable are required")
        first = rows[0]["metrics"]
        try:
            identities[kind] = execution_identity(first["cpu_execution"])
        except ValueError as error:
            failures.append(f"{kind}: invalid cpu_execution identity: {error}")
        for row in rows:
            if row["tokens"] != expected_tokens:
                failures.append(f"{kind}: generated tokens differ")
            for key in ("cpu_execution", "kv_cache_bytes", "kv_cache_capacity_bytes"):
                if row["metrics"][key] != first[key]:
                    failures.append(f"{kind}: sample identity differs for {key}")
        medians[kind] = {key: statistics.median(row["metrics"][key] for row in rows)
                         for key in (*TIMINGS, *MEMORY, "kv_cache_bytes", "kv_cache_capacity_bytes")}
        for key in TIMINGS:
            values = [row["metrics"][key] for row in rows]
            if max(values) / min(values) > SAMPLE_SPREAD_LIMIT:
                failures.append(f"{kind}: unstable {key} spread={max(values) / min(values):.4f}")
    if len(identities) == 2 and identities["current"] != identities["reference"]:
        failures.append("cpu_execution configuration differs between current and reference")
    for key in ("kv_cache_bytes", "kv_cache_capacity_bytes"):
        if medians["current"][key] != medians["reference"][key]:
            failures.append(f"logical {key} differs")
    ratios = {}
    for key in (*TIMINGS, *MEMORY):
        baseline, actual = medians["reference"][key], medians["current"][key]
        ratio = actual / baseline if baseline else (1.0 if actual == 0 else math.inf)
        ratios[key] = ratio if math.isfinite(ratio) else None
        if key == "profile_decode_tokens_per_sec":
            passed = ratio >= THROUGHPUT_MINIMUM
        elif key in MEMORY:
            passed = ratio <= RSS_LIMIT
        else:
            passed = ratio <= LATENCY_LIMIT
        if not passed:
            failures.append(f"regressed {key} ratio={ratio:.4f}")
    return {"status": "failed" if failures else "passed", "failures": failures,
            "medians": medians, "current_over_reference": ratios}


def sample_pair(*, current, reference, model, case, cpus, directory, decode_tokens=8, cpu_isa=None):
    if cpu_isa not in (None, 'avx2', 'avx512'):
        raise ValueError('invalid paired CPU ISA')
    directory.mkdir(parents=True, exist_ok=False)
    binaries = {"current": current, "reference": reference}
    hashes = {kind: digest(path) for kind, path in binaries.items()}
    manifest = model / "qif.json" if model.is_dir() else model
    artifact_hash, scope = digest(manifest), "manifest" if model.is_dir() else "whole_file"
    samples, raw = {"reference": [], "current": []}, []
    before = cpu_counters(cpus)
    for index in range(4):
        # First pair is a recorded warmup, then alternate the first executable.
        order = ("reference", "current") if index % 2 == 0 else ("current", "reference")
        for kind in order:
            label = f"{kind}-{'warmup' if index == 0 else index}"
            report_path = directory / f"{label}.json"
            command = [str(binaries[kind]), "generate", "--backend", "cpu", "--input", str(model),
                       "--tokens", ",".join(map(str, case["tokens"])), "--threads", str(case["threads"]),
                       "--max-new-tokens", str(decode_tokens), "--max-sequence-length", str(len(case["tokens"]) + decode_tokens + 8),
                       "--prefill-chunk-size", "128", "--temperature", "0", "--eos-token-id", "151935",
                       "--profile", "--profile-report", str(report_path)]
            if cpu_isa:
                command.extend(["--cpu-isa", cpu_isa])
            started = time.monotonic()
            process_path = directory / f"{label}.process.json"
            with (directory / f"{label}.log").open("w") as output:
                run_profiled(command, stdout=output, cpus=cpus, report_path=process_path,
                             binding={"label": label, "cli_sha256": hashes[kind],
                                      "artifact_sha256": artifact_hash, "artifact_digest_scope": scope},
                             timeout=3600)
            text = (directory / f"{label}.log").read_text()
            row = validate_sample(json.loads(report_path.read_text()), generated_tokens(text), case,
                                  hashes[kind], artifact_hash, scope, decode_tokens=decode_tokens)
            raw.append({"label": label, "wall_seconds": time.monotonic() - started,
                        "report": report_path.name, "sha256": digest(report_path),
                        "stdout_sha256": digest(directory / f"{label}.log"),
                        "process_report": process_path.name, "process_sha256": digest(process_path),
                        "cpu_execution": row["metrics"]["cpu_execution"]})
            if index:
                samples[kind].append(row)
    result = compare(samples)
    # Warmup must execute the same workload too; the measured samples gate tokens.
    for kind, path in binaries.items():
        if digest(path) != hashes[kind]:
            raise ValueError("executable changed during sampling")
    after = cpu_counters(cpus)
    fraction = steal_fraction(before, after, cpus)
    if fraction > 0.01:
        result["failures"].append(f"CPU steal fraction exceeded 0.01: {fraction}")
        result["status"] = "failed"
    return {**result, "raw": raw, "cpu_before": before, "cpu_after": after,
            "steal_fraction": fraction, "cli_sha256": hashes,
            "tokens": samples["reference"][0]["tokens"]}
