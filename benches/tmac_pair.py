"""Single-core GGML Q4_0 T-MAC regression against the pre-streaming CLI."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

from independent_head import PROMPT as TINY_PROMPT
from llama_compare import FIXTURE
from workload import (SAMPLE_SPREAD_LIMIT, TIMINGS, cpu_counters, digest,
                      generated_tokens, grouped_gqa_rows, host_report, physical_cpus, steal_fraction)

TINY_HASH = "da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556"
DECODE = 32
FIXED = ("kv_cache_bytes", "kv_cache_capacity_bytes", "kv_cache_allocated_bytes",
         "prefill_workspace_allocated_bytes", "workspace_allocated_bytes", "shared_lm_head_bytes")
METRICS = (*TIMINGS, "peak_rss_kib", "resident_rss_kib_after_load")


def check_dispatch(trace, length, wide, *, tiny=False):
    # Seven projections per layer, including both feed-forward branches.
    # TinyLlama has 22 layers and 32:4:64 attention. Its 4-head KV cache
    # never enters Qwen3's 16:8:128 grouped decode.
    if tiny:
        layers, hidden, query, kv, intermediate = 22, 2048, 2048, 256, 5632
    else:
        layers, hidden, query, kv, intermediate = 28, 1024, 2048, 1024, 3072
    projections = layers * 7
    elements = layers * (query + 2 * kv + 2 * hidden + 2 * intermediate)
    for phase, tokens, forwards in [("prefill", length, math.ceil(length / 128)),
                                    ("decode", DECODE, DECODE)]:
        outputs = dict.fromkeys(("avx512x16", "avx2x8", "avx2x1", "neon", "scalar"), 0)
        outputs["avx512x16" if wide else "avx2x8"] = tokens * elements
        expected = dict(projections=forwards * projections, rows=tokens * projections, output_elements=outputs)
        if phase == "decode" and not tiny:
            grouped = grouped_gqa_rows(length, DECODE, 1)
            if grouped:
                expected["grouped_gqa_rows"] = grouped
        if not trace or trace.get(phase) != expected:
            raise ValueError(f"incomplete or unexpected LUT4 {phase} dispatch")


def assess(samples, length, wide, *, tiny=False):
    failures, medians = [], {}
    first = samples["reference"][0]
    for side in ("reference", "current"):
        rows = samples[side]
        if len(rows) != 6:
            raise ValueError("one warmup and five pairs required")
        for row in rows:
            metrics = row["metrics"]
            if side == "current":
                check_dispatch(metrics.get("tmac_execution"), length, wide, tiny=tiny)
            if (metrics["cpu_execution"] is not None or metrics["kv_cache_dtype"] != "f32"
                    or metrics["prefill_chunk_size"] != min(128, length)
                    or metrics["max_sequence_length"] != length + DECODE + 8
                    or metrics["decode_tokens"] != DECODE or len(row["tokens"]) != DECODE
                    or metrics["shared_lm_head_bytes"] != (0 if tiny else 622329856)):
                raise ValueError("unexpected T-MAC workload")
            if row["tokens"] != first["tokens"]:
                raise ValueError("greedy tokens differ")
            if any(metrics[key] != first["metrics"][key] for key in FIXED):
                raise ValueError("KV, workspace or shared head allocation differs")
            if not 0 <= row["steal"] <= .01:
                failures.append(f'{side} {row["label"]} steal={row["steal"]:.5f}')
        medians[side] = {}
        for key in METRICS:
            values = [row["metrics"][key] for row in rows]
            if any(not math.isfinite(x) or x <= 0 for x in values):
                raise ValueError(f"invalid {key}")
            medians[side][key] = statistics.median(values[1:])
            if key in TIMINGS and max(values[1:])/min(values[1:]) > SAMPLE_SPREAD_LIMIT:
                failures.append(f"{side} unstable {key}")
    ratios = {k: medians["current"][k] / medians["reference"][k] for k in METRICS}
    for key, ratio in ratios.items():
        if key == "profile_decode_tokens_per_sec":
            ok = ratio >= .95
        else:
            ok = ratio <= 1.10
        if not ok:
            failures.append(f"{key} ratio {ratio:.4f}")
    return dict(accepted=not failures, failures=failures, medians=medians,
                current_over_reference=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("current", "reference", "model", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--tinyllama", action="store_true",
                        help="Check the pinned TinyLlama Q4_0 GGUF at 26, 256 and 1920 tokens")
    args = parser.parse_args()
    cores = physical_cpus()[:1]
    os.sched_setaffinity(0, cores)
    flags = next(l.split(":", 1)[1].split() for l in Path("/proc/cpuinfo").read_text().splitlines()
                 if l.startswith("flags"))
    if "avx2" not in flags:
        parser.error("requires x86 AVX2")
    args.output.mkdir(parents=True, exist_ok=False)
    model_hash = digest(args.model)
    if args.tinyllama and model_hash != TINY_HASH:
        parser.error("expected the pinned TinyLlama Q4_0 GGUF")
    binaries = {side: getattr(args, side).resolve() for side in ("current", "reference")}
    hashes = {side: digest(cli) for side, cli in binaries.items()}
    if hashes["current"] == hashes["reference"]:
        parser.error("identical executables")
    summary = dict(host=host_report(cores), cli_sha256=hashes, artifact_sha256=model_hash,
                   current=os.environ["GITHUB_SHA"], reference=os.environ["TMAC_REFERENCE"],
                   cases={})
    lengths = (26, 256, 1920) if args.tinyllama else (26, 256, 2048)
    summary["workload"] = "tinyllama" if args.tinyllama else "qwen3"
    for length in lengths:
        if args.tinyllama:
            tokens = (TINY_PROMPT * math.ceil(length / len(TINY_PROMPT)))[:length]
        else:
            tokens = FIXTURE["SHORT"] if length == 26 else FIXTURE["LONG_PATTERN"] * (length//8)
        samples = {"reference": [], "current": []}
        for pair in range(6):
            for side in (("reference", "current") if pair % 2 == 0 else ("current", "reference")):
                label = f"{length}-{pair}-{side}"
                report = args.output / f"{label}.json"
                cmd = [binaries[side], "generate", "--backend", "t-mac", "--input", args.model,
                       "--temperature", "0", "--tokens", ",".join(map(str, tokens)),
                       "--prefill-chunk-size", "128", "--kv-cache-dtype", "f32", "--ignore-eos",
                       "--max-sequence-length", str(length + DECODE + 8), "--max-new-tokens",
                       str(DECODE), "--profile-report", report]
                before = cpu_counters(cores)
                result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=900, check=True)
                steal = steal_fraction(before, cpu_counters(cores))
                row = json.loads(report.read_text())
                if (row["artifact_digest_scope"] != "whole_file" or row["artifact_sha256"] != model_hash
                        or row["cli_sha256"] != hashes[side]):
                    raise ValueError("model or CLI mismatch")
                (args.output / f"{label}.log").write_text(result.stdout)
                samples[side].append(dict(label=label, tokens=generated_tokens(result.stdout),
                                          metrics=row["metrics"], steal=steal))
        assessment = assess(samples, length, "avx512f" in flags, tiny=args.tinyllama)
        print(length, assessment, flush=True)
        summary["cases"][length] = dict(**assessment, samples=samples)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    if not all(case["accepted"] for case in summary["cases"].values()):
        raise SystemExit("T-MAC stable same-model regression criteria not met")


if __name__ == "__main__":
    main()
