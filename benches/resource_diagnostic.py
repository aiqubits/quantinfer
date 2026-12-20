"""Standalone Qwen3-0.6B diagnostic observations, never acceptance results."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from process_telemetry import run_profiled
from workload import digest, generated_tokens, host_report, physical_cpus, validate_sample

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "3c591e6704056afc9a070ac5d2977138a04b1419"
OBSERVER = "apps/quantinfer-cli/src/commands/phase_resources.rs"
PATCH = ROOT / "benches/fixtures/reference-phase-resources-3c591.json"
FIXTURE = ROOT / "benches/fixtures/qwen3-resource-diagnostic.json"
EVENTS = "cycles:u,instructions:u,ref-cycles:u,task-clock,context-switches,page-faults"
PHASES = ["model_read", "model_setup", "prefill", "decode_loop"]
REFERENCE_KIND = "reference_algorithm_with_observer"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def git(root, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=root, text=True).strip()


def source_blob(relative):
    path = ROOT / relative
    committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT)
    require(path.read_bytes() == committed, f"uncommitted diagnostic source: {relative}")
    return committed


def observer_patch():
    fixture = read(PATCH)
    require(fixture["base_commit"] == REFERENCE, "observer patch base differs")
    blob = ("\n".join(fixture["patch_lines"]) + "\n").encode()
    require(hashlib.sha256(blob).hexdigest() == fixture["patch_sha256"], "observer patch bytes differ")
    return blob


def prepare_overlay(reference, patch, observer, manifest, expected_base=REFERENCE):
    """Fail before compilation if the clean base or any overlay operation differs."""
    reference = reference.resolve()
    require(not manifest.exists(), "reference preparation manifest already exists")
    result = {"schema_version": 1, "status": "preparing",
              "not_an_acceptance_reference": True, "base_commit": expected_base,
              "source": str(reference), "patch_path": str(patch.resolve()), "patch_sha256": digest(patch),
              "observer_module_sha256": digest(observer)}
    write(manifest, result)
    try:
        require(git(reference, "rev-parse", "HEAD") == expected_base, "diagnostic base differs")
        require(not git(reference, "status", "--porcelain"), "diagnostic base must be a clean copy")
        subprocess.run(["git", "apply", "--check", str(patch.resolve())], cwd=reference, check=True)
        subprocess.run(["git", "apply", str(patch.resolve())], cwd=reference, check=True)
        target = reference / OBSERVER
        require(not target.exists(), "observer already exists in reference copy")
        shutil.copyfile(observer, target)
        changed = git(reference, "diff", "HEAD", "--name-only").splitlines()
        require(changed == ["apps/quantinfer-cli/src/commands/generate.rs",
                            "apps/quantinfer-cli/src/commands/mod.rs"], "overlay changed algorithm files")
        require(git(reference, "ls-files", "--others", "--exclude-standard").splitlines() == [OBSERVER],
                "unexpected untracked reference files")
        result["overlay_files"] = {name: digest(reference / name) for name in [*changed, OBSERVER]}
        result["status"] = "prepared"
        write(manifest, result)
    except BaseException as error:
        result.update(status="preparation_error", error=str(error))
        write(manifest, result)
        raise
    return result


def validate_overlay(manifest):
    require(manifest["status"] == "prepared" and manifest["not_an_acceptance_reference"] is True,
            "reference observer preparation incomplete")
    require(manifest["base_commit"] == REFERENCE, "original reference algorithm differs")
    require(manifest["patch_sha256"] == hashlib.sha256(observer_patch()).hexdigest(),
            "diagnostic overlay patch differs")
    require(digest(Path(manifest["patch_path"])) == manifest["patch_sha256"], "raw observer patch changed")
    require(manifest["observer_module_sha256"] == digest(ROOT / OBSERVER), "observer implementation differs")
    reference = Path(manifest["source"])
    require(git(reference, "rev-parse", "HEAD") == REFERENCE, "reference copy moved")
    for name, expected in manifest["overlay_files"].items():
        require(digest(reference / name) == expected, f"reference overlay file changed: {name}")
    require(git(reference, "diff", "HEAD", "--name-only").splitlines() == [
        "apps/quantinfer-cli/src/commands/generate.rs", "apps/quantinfer-cli/src/commands/mod.rs"],
        "reference algorithm changes outside the observer")
    require(git(reference, "ls-files", "--others", "--exclude-standard").splitlines() == [OBSERVER],
            "unexpected reference-copy additions")


def perf_rows(text):
    """Preserve counter strings, units and multiplexing fields without rescaling."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [part.strip() for part in line.split(";")]
        state = "unparsed"
        if len(fields) >= 3 and fields[2]:
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", fields[0]):
                state = "counted"
            elif fields[0] in ("<not counted>", "<not supported>"):
                state = "unavailable"
        rows.append({"status": state, "raw": line, "fields": fields,
                     "value_text": fields[0], "event": fields[2] if len(fields) >= 3 else None})
    return rows


def perf_command(executable, output, command):
    return [str(executable), "stat", "--no-big-num", "--no-scale", "-x", ";",
            "-e", EVENTS, "-o", str(output), "--", *map(str, command)]


def probe_perf(directory, candidates=None):
    directory.mkdir()
    if candidates is None:
        paths = ([shutil.which("perf")] if shutil.which("perf") else [])
        paths += [str(p) for p in sorted(Path("/usr/lib/linux-tools").glob("*/perf"))
                  if p.is_file() and os.access(p, os.X_OK)]
        candidates = list(dict.fromkeys(paths))
    attempts = []
    for index, executable in enumerate(candidates):
        output = directory / f"probe-{index}.csv"
        log = directory / f"probe-{index}.log"
        command = perf_command(executable, output, [sys.executable, "-c", "sum(range(10000))"])
        with log.open("x") as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=30, env={**os.environ, "LC_ALL": "C"})
                code, error = result.returncode, None
            except (OSError, subprocess.TimeoutExpired) as exc:
                code, error = None, str(exc)
        rows = perf_rows(output.read_text()) if output.exists() else []
        usable = code == 0 and any(row["status"] == "counted"
                                  and ("cycles" in row["event"] or "instructions" in row["event"])
                                  for row in rows)
        attempts.append({"command": command, "exit_code": code, "error": error, "usable": usable,
                         "log": log.name, "log_sha256": digest(log), "rows": rows,
                         "csv": output.name if output.exists() else None,
                         "csv_sha256": digest(output) if output.exists() else None})
        if usable:
            return {"status": "observed", "executable": str(executable),
                    "executable_sha256": digest(Path(executable)), "attempts": attempts}
    return {"status": "unavailable", "reason": "no permitted hardware perf counters",
            "executable": None, "attempts": attempts}


def validate_phases(profile):
    trace = profile["diagnostics"]["phase_resources"]
    require(trace["schema_version"] == 1 and trace["source"] == "/proc/self/stat",
            "phase observer schema/source differs")
    require([row["phase"] for row in trace["phases"]] == PHASES, "phase coverage differs")
    frequency = trace["clock_ticks_per_second"]
    hz = frequency.get("value") if frequency["status"] == "observed" else None
    if hz is None:
        require(frequency["status"] == "unavailable" and frequency["reason"], "missing tick units reason")
    else:
        require(type(hz) is int and hz > 0, "invalid tick frequency")
    identities = set()
    all_cpu_observed = True
    for phase in trace["phases"]:
        require(math.isfinite(phase["wall_seconds"]) and phase["wall_seconds"] >= 0, "phase wall invalid")
        before, after, delta = phase["before"], phase["after"], phase["delta"]
        for snapshot in (before, after):
            if snapshot["status"] == "unavailable":
                require(snapshot["reason"], "missing snapshot failure reason")
            else:
                require(snapshot["status"] == "observed", "unknown snapshot status")
        if delta["status"] == "unavailable":
            require(delta["reason"], "missing counter failure reason")
            all_cpu_observed = False
            continue
        require(delta["status"] == before["status"] == after["status"] == "observed",
                "unavailable counters represented as observed")
        a, b = before["counters"], after["counters"]
        require((a["pid"], a["started_ticks"]) == (b["pid"], b["started_ticks"]), "process identity changed")
        identities.add((a["pid"], a["started_ticks"]))
        for key in ("user_ticks", "system_ticks", "minor_page_faults", "major_page_faults"):
            require(type(a[key]) is int and type(b[key]) is int and 0 <= a[key] <= b[key],
                    "invalid/backwards phase counter")
            require(delta[key] == b[key] - a[key], "phase counter delta differs")
        seconds = delta["cpu_seconds"]
        if hz is None:
            require(seconds is None, "CPU seconds claimed without tick units")
            all_cpu_observed = False
        else:
            expected = (delta["user_ticks"] + delta["system_ticks"]) / hz
            require(isinstance(seconds, (int, float)) and math.isfinite(seconds)
                    and math.isclose(seconds, expected, rel_tol=1e-12, abs_tol=1e-12),
                    "phase CPU conversion differs")
    require(len(identities) <= 1, "phase snapshots mix processes")
    return all_cpu_observed


def diagnostic_pair(current, reference, model, case, tokens, cpus, directory, report, save, plan):
    """One recorded warmup and three samples per executable; never compare/gate them."""
    hashes = {"current": digest(current), REFERENCE_KIND: digest(reference)}
    artifact = digest(model)
    logical_kv = None
    for index in range(4):
        order = (REFERENCE_KIND, "current") if index % 2 == 0 else ("current", REFERENCE_KIND)
        for kind in order:
            if plan["status"] == "observed":
                require(digest(Path(plan["executable"])) == plan["executable_sha256"],
                        "perf executable changed after preflight")
            label = f"{kind}-{'warmup' if index == 0 else index}"
            path = directory / (label + ".json")
            cli = current if kind == "current" else reference
            command = [str(cli), "generate", "--backend", "cpu", "--input", str(model),
                       "--tokens", ",".join(map(str, case["tokens"])), "--threads", str(case["threads"]),
                       "--max-new-tokens", "8", "--max-sequence-length", str(len(case["tokens"]) + 16),
                       "--prefill-chunk-size", "128", "--temperature", "0", "--eos-token-id", "151935",
                       "--profile", "--profile-report", str(path), "--trace-phase-resources"]
            observed = directory / (label + ".perf.csv")
            executed = perf_command(plan["executable"], observed, command) if plan["status"] == "observed" else command
            entry = {"label": label, "warmup": index == 0, "cli_sha256": hashes[kind],
                     "cli_command": command, "executed_command": executed, "status": "running"}
            report["samples"].append(entry)
            save()
            try:
                with path.with_suffix(".log").open("x") as stream:
                    run_profiled(executed, stdout=stream, cpus=cpus,
                                 report_path=directory / (label + ".process.json"),
                                 binding={"label": label, "cli_sha256": hashes[kind],
                                          "artifact_sha256": artifact, "artifact_digest_scope": "whole_file",
                                          "diagnostic_only": True}, timeout=3600)
                raw = read(path)
                actual_tokens = generated_tokens(path.with_suffix(".log").read_text())
                validate_sample(raw, actual_tokens, case, hashes[kind], artifact, "whole_file")
                require(actual_tokens == tokens, "diagnostic generated tokens differ from original case")
                work = {key: raw["metrics"][key] for key in ("kv_cache_bytes", "kv_cache_capacity_bytes")}
                if logical_kv is None:
                    logical_kv = work
                    report["logical_kv_identity"] = work
                require(work == logical_kv, "logical KV work changed between diagnostic processes")
                entry["phase_cpu_observed"] = validate_phases(raw)
                entry["perf_rows"] = perf_rows(observed.read_text()) if observed.exists() else None
                entry["status"] = "diagnostic_validated"
            except BaseException as error:
                entry.update(status="error", error=str(error))
                raise
            finally:
                entry["files"] = {p.name: digest(p) for p in directory.glob(label + ".*") if p.is_file()}
                save()
    require(digest(model) == artifact and digest(current) == hashes["current"]
            and digest(reference) == hashes[REFERENCE_KIND], "artifact/executable changed during diagnostics")


def run(args):
    require(os.uname().machine == "x86_64", "Qwen3 resource diagnostics require Linux x86_64")
    require(git(ROOT, "rev-parse", "HEAD") == args.current_commit, "current checkout differs")
    for name in ("benches/resource_diagnostic.py", "benches/workload.py",
                 "benches/process_telemetry.py", "model-zoo/manifests/qwen3-0.6b.json",
                 "apps/quantinfer-cli/src/commands/generate.rs", str(PATCH.relative_to(ROOT)),
                 str(FIXTURE.relative_to(ROOT)), OBSERVER):
        source_blob(name)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = read(FIXTURE)
    pinned = read(ROOT / "model-zoo/manifests/qwen3-0.6b.json")
    require(fixture["model_id"] == pinned["model_id"]
            and fixture["source_revision"] == pinned["source_revision"], "checkpoint differs")
    require(fixture["reference_commit"] == REFERENCE, "fixture changes original reference")
    case = {"name": fixture["case"], "threads": 2,
            "tokens": fixture["token_pattern"] * (256 // len(fixture["token_pattern"]))}
    require(len(case["tokens"]) == 256 and case["name"] == "q4_0-single-none-256-t2",
            "fixed diagnostic case differs")
    cpus = physical_cpus()[:2]
    require(len(cpus) == 2, "two physical cores in one package/node required")
    report = {"schema_version": 1, "status": "diagnostic_running", "diagnostic_only": True,
              "acceptance_result": None, "historical_failure_preserved": fixture["original_failure"],
              "current_checkout_commit": args.current_commit,
              "model_id": fixture["model_id"], "source_revision": fixture["source_revision"],
              "source_manifest_sha256": digest(ROOT / "model-zoo/manifests/qwen3-0.6b.json"),
              "expected_source_files": [*pinned["artifacts"], pinned["weights"]],
              "fixture_sha256": digest(FIXTURE),
              "driver_sha256": digest(Path(__file__)), "samples": [], "host_before": host_report(cpus),
              "scope": "Qwen3-0.6B, fixed original Q4 SINGLE-none/256/t2 case. Optional instrumentation perturbs timing. Prior full-matrix case order and host history are not reproduced; no exclusive-host, cold-cache, acceptance or historical root-cause claim.",
              "process_resource_scope": "CLI plus perf wrapper/descendants if perf enabled; per-phase procfs counters cover CLI threads only"}
    def save():
        write(args.output / "diagnostic.json", report)
    save()
    try:
        manifest = read(args.reference_manifest)
        validate_overlay(manifest)
        report["reference_algorithm_observer"] = manifest
        report["reference_preparation_sha256"] = digest(args.reference_manifest)
        if args.model:
            model = args.model.resolve()
            report["input_mode"] = "existing original artifact; complete SHA verified"
        else:
            require(args.source and args.converter, "provide --model or both --source and --converter")
            pinned = read(ROOT / "model-zoo/manifests/qwen3-0.6b.json")
            for item in [*pinned["artifacts"], pinned["weights"]]:
                require(digest(args.source / item["path"]) == item["sha256"], "pinned source input differs")
            report["input_mode"] = "converted from individually verified pinned source files"
            model = args.output / "temporary-model"
            command = [str(args.converter.resolve()), "--config", str(args.source / "config.json"),
                       "--weights", str(args.source / "model.safetensors"), "--tokenizer", str(args.source / "tokenizer.json"),
                       "--tokenizer-config", str(args.source / "tokenizer_config.json"),
                       "--quantize", "q4_0", "--output", str(model), "--qif-profile", "single", "--qif-codec", "none"]
            report["conversion_command"] = command
            report["converter_sha256"] = digest(args.converter)
            save()
            with (args.output / "conversion.log").open("x") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=900)
        actual = digest(model)
        report["artifact_sha256"] = actual
        save()
        require(actual == fixture["artifact_sha256"], "original Q4 artifact SHA differs; no model process started")
        os.sched_setaffinity(0, cpus)
        os.environ["LC_ALL"] = "C"
        plan = probe_perf(args.output / "perf-preflight")
        report["perf"] = plan
        report["case"] = case
        save()
        diagnostic_pair(args.current_cli.resolve(), args.reference_cli.resolve(), model, case,
                        fixture["expected_generated_tokens"], cpus, args.output, report, save, plan)
        validate_overlay(manifest)
        require(digest(args.reference_manifest) == report["reference_preparation_sha256"],
                "reference preparation changed")
        report.update(status="diagnostic_complete", host_after=host_report(cpus),
                      all_phase_cpu_observed=all(r["phase_cpu_observed"] for r in report["samples"]))
        save()
    except BaseException as error:
        report.update(status="diagnostic_error", error=str(error))
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare-reference")
    prepare.add_argument("--reference", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    execute = modes.add_parser("run")
    for name in ("current-cli", "reference-cli", "reference-manifest", "output"):
        execute.add_argument("--" + name, type=Path, required=True)
    execute.add_argument("--current-commit", required=True)
    for name in ("source", "converter", "model"):
        execute.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare-reference":
        for name in ("benches/resource_diagnostic.py", str(PATCH.relative_to(ROOT)), OBSERVER):
            source_blob(name)
        raw_patch = args.manifest.with_suffix(".patch")
        require(not raw_patch.exists(), "raw diagnostic patch already exists")
        raw_patch.write_bytes(observer_patch())
        prepared = prepare_overlay(args.reference, raw_patch, ROOT / OBSERVER, args.manifest)
        prepared["prepared_by_commit"] = git(ROOT, "rev-parse", "HEAD")
        prepared["preparer_sha256"] = digest(Path(__file__))
        write(args.manifest, prepared)
    else:
        run(args)


if __name__ == "__main__":
    main()
