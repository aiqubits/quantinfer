"""Pinned Qwen3-0.6B CPU/RSS matrix; artifacts are prepared and removed sequentially."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from workload import (LATENCY_LIMIT, THROUGHPUT_MINIMUM, RSS_LIMIT, SAMPLE_SPREAD_LIMIT,
                      digest, host_report, inventory, physical_cpus, sample_pair)

ROOT = Path(__file__).resolve().parents[1]
SHORT = [151644, 872, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 17841, 448,
         1172, 279, 1372, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
LONG_PATTERN = [785, 14796, 27455, 3267, 279, 11340, 14126, 624]


def configurations(threads, long_context, *, ggml_pair=False):
    # A representative matrix, rather than an unbounded Cartesian product.
    cases = [dict(dtype="f32", profile="single", codec="none", workloads=[(26, threads)]),
             dict(dtype="q8_0", profile="single", codec="none", workloads=[(256, threads)])]
    paired = [(26, 1), (26, threads), (256, 1), (256, threads)]
    if long_context:
        paired.append((2048, threads))
    for profile in ("single", "package"):
        for codec in ("none", "lz4", "zstd"):
            workloads = [(26, threads)]
            if (profile, codec) == ("single", "none"):
                workloads = paired
            cases.append(dict(dtype="q4_0", profile=profile, codec=codec, workloads=workloads))
    for dtype in ("q4_k", "q5_k", "q6_k"):
        cases.append(dict(dtype=dtype, profile="single", codec="none", workloads=[(256, threads)]))
        cases.append(dict(dtype=dtype, profile="gguf", codec="none", workloads=[(256, threads)]))
    cases.append(dict(dtype="q4_0", profile="gguf", codec="none",
                      workloads=paired.copy() if ggml_pair else [(256, threads)]))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current-cli", "reference-cli", "converter", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("current-commit", "reference-commit"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--long-context", action="store_true")
    parser.add_argument("--only", help="comma-separated artifact labels for an explicitly partial run")
    parser.add_argument("--retain-q4-for-replay", action="store_true",
                        help="keep the measured Q4 QIF or GGUF file for a separate state comparison")
    isa = parser.add_mutually_exclusive_group()
    for name in ("avx2", "avx512"):
        isa.add_argument(f"--{name}-only", action="store_const", dest="cpu_isa", const=name,
                         help=f"force {name.upper()} on both sides of the strict Q4_0 GGUF replay")
    args = parser.parse_args()
    ggml_pair = args.retain_q4_for_replay and args.only == "q4_0-gguf-none"
    if args.retain_q4_for_replay and not ggml_pair and args.only != "q4_0-single-none":
        parser.error("--retain-q4-for-replay requires a single uncompressed Q4_0 QIF or GGUF")
    if args.cpu_isa and not ggml_pair:
        parser.error(f"--{args.cpu_isa}-only requires a retained Q4_0 GGUF pair")
    if ggml_pair and not args.long_context:
        parser.error("GGUF replay requires --long-context")
    for name in ("current_commit", "reference_commit"):
        if not re.fullmatch(r"[a-f0-9]{40}", getattr(args, name)):
            parser.error("code commits must be full SHAs")
    if os.uname().machine != "x86_64":
        parser.error("this acceptance matrix requires Linux x86_64")
    cpus = physical_cpus()
    if len(cpus) < 2:
        parser.error("at least two physical cores in one package/NUMA node are required")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("current_cli", "reference_cli", "converter", "source"):
        setattr(args, name, getattr(args, name).resolve())
    manifest_path = ROOT / "model-zoo/manifests/qwen3-0.6b.json"
    manifest = json.loads(manifest_path.read_text())
    records = [*manifest["artifacts"], manifest["weights"]]
    for item in records:
        if digest(args.source / item["path"]) != item["sha256"]:
            raise ValueError(f"source hash mismatch: {item['path']}")
    report = {"schema_version": 1, "status": "running", "model_id": manifest["model_id"],
              "source_revision": manifest["source_revision"], "source_files": records,
              "source_manifest_sha256": digest(manifest_path),
              "code_commits": {"current": args.current_commit, "reference": args.reference_commit},
              "driver_sha256": digest(Path(__file__)), "sampler_sha256": digest(ROOT / "benches/workload.py"),
              "process_telemetry_sha256": digest(ROOT / "benches/process_telemetry.py"),
              "converter_sha256": digest(args.converter), "host_before": host_report(cpus),
              "cache_policy": "warm OS file cache after one recorded process warmup per executable/case",
              "isolation": "fixed physical-core affinity; no exclusive-host claim; spread and steal gates apply",
              "workload": "eight greedy tokens; EOS override 151935; synthetic throughput, not task accuracy",
              "limits": {"latency_ratio": LATENCY_LIMIT, "minimum_throughput_ratio": THROUGHPUT_MINIMUM,
                         "memory_ratio": RSS_LIMIT, "sample_max_min": SAMPLE_SPREAD_LIMIT, "steal_fraction": 0.01},
              "partial_labels": args.only, "long_context": args.long_context, "artifacts": []}
    if args.cpu_isa:
        report[f"{args.cpu_isa}_only"] = True
    summary = args.output / "summary.json"

    def save():
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    save()
    try:
        seen = set()
        selected = set(args.only.split(",")) if args.only else None
        for config in configurations(len(cpus), args.long_context, ggml_pair=ggml_pair):
            label = "-".join(config[key] for key in ("dtype", "profile", "codec"))
            if selected and label not in selected:
                continue
            seen.add(label)
            artifact = args.output / "temporary-model"
            command = [str(args.converter), "--config", str(args.source / "config.json"),
                       "--weights", str(args.source / "model.safetensors"),
                       "--tokenizer", str(args.source / "tokenizer.json"),
                       "--tokenizer-config", str(args.source / "tokenizer_config.json"),
                       "--quantize", config["dtype"], "--output", str(artifact)]
            if config["profile"] == "gguf":
                command += ["--output-format", "gguf", "--gguf-layout", "ggml", "--tokenizer-pre", "qwen2"]
            else:
                command += ["--qif-profile", config["profile"], "--qif-codec", config["codec"]]
                if config["profile"] == "package":
                    command += ["--max-shard-bytes", "67108864"]
            entry = {"label": label, "configuration": config, "cases": []}
            report["artifacts"].append(entry)
            save()
            print(f"prepare={label}", flush=True)
            with (args.output / f"{label}-conversion.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            original = inventory(artifact)
            entry["files"] = original
            for length, threads in config["workloads"]:
                tokens = SHORT if length == 26 else (LONG_PATTERN * (length // len(LONG_PATTERN)))
                case = {"name": f"{label}-{length}-t{threads}", "tokens": tokens, "threads": threads}
                print(f"sample={case['name']}", flush=True)
                result = sample_pair(current=args.current_cli, reference=args.reference_cli,
                                     model=artifact, case=case, cpus=cpus,
                                     directory=args.output / case["name"], cpu_isa=args.cpu_isa)
                entry["cases"].append({"case": case, **result})
                save()
                print(f"result={result['status']} failures={result['failures']}", flush=True)
            if inventory(artifact) != original:
                raise ValueError(f"artifact changed during sampling: {label}")
            if args.retain_q4_for_replay:
                continue
            if artifact.is_dir():
                shutil.rmtree(artifact)
            else:
                artifact.unlink()
        if not seen or selected and seen != selected:
            raise ValueError("unknown or empty artifact selection")
        report["host_after"] = host_report(cpus)
        report["status"] = "failed" if any(c["status"] != "passed" for a in report["artifacts"] for c in a["cases"]) else "passed"
        save()
        if report["status"] != "passed":
            raise SystemExit("workload matrix failed; inspect summary.json and all raw samples")
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
