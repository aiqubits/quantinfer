"""Check the pinned Qwen3 software acceptance evidence inventory, offline.

This checks source/report identity and reviewed outcomes. It neither runs a
model nor authenticates remote reports or proves their numerical assertions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


SOURCE_ROOTS = (
    "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "crates", "backends",
    "adapters", "targets", "apps", "bindings", "tools/quantinfer-convert",
    "model-zoo", "tests", "benches", ".github/workflows/model-conformance.yml",
    ".github/workflows/qwen3-calibration.yml", ".github/workflows/qwen3-kv.yml",
    ".github/workflows/qwen3-memory.yml", ".github/workflows/qwen3-service.yml",
    ".github/workflows/qwen3-task-quality.yml", ".github/workflows/qwen3-workload.yml",
)
REQUIRED = {
    "baseline_ci", "model_smoke", "k_numerics", "public_quality",
    "awq", "gptq", "autoround", "memory_service", "f16_kv",
}
OBSERVATIONS = {"attention_performance", "legacy_gptq", "main_cpu_matrix"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_evidence(base, item):
    name = item["path"]
    path = (base / name).resolve()
    require(not Path(name).is_absolute() and path.is_relative_to(base.resolve()),
            "evidence path escapes the inventory")
    require(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]), "invalid evidence digest")
    require(digest(path) == item["sha256"], f"evidence digest mismatch: {name}")
    return json.loads(path.read_text())


def verify_execution_source(repository, snapshot):
    require(snapshot["roots"] == list(SOURCE_ROOTS), "execution source roots changed")
    paths = subprocess.check_output(
        ["git", "-C", str(repository), "ls-files", "--", *SOURCE_ROOTS], text=True,
    ).splitlines()
    require(paths and set(paths) == set(snapshot["files"]), "execution source file set changed")
    for path in paths:
        require(digest(repository / path) == snapshot["files"][path],
                f"execution source changed: {path}")


def reviewed_passed(name, report):
    """Interpret only the fixed review schemas used by this inventory."""
    if name == "baseline_ci":
        rows = [r for r in report["records"] if r["label"] == "CI"]
        require(len(rows) == 1 and len(rows[0]["jobs"]) == 7, "incomplete baseline CI")
        require(len({j["name"] for j in rows[0]["jobs"]}) == 7, "duplicate baseline CI jobs")
        return rows[0]["conclusion"] == "success" and all(
            j["conclusion"] == "success" and j["actual_checkout"] == report["head"]
            for j in rows[0]["jobs"])
    if name == "public_quality":
        require(report["variants_verified"] == 7 and
                len(report["all311_inventory_comparisons"]) == 7, "incomplete public quality")
        require({r["variant"] for r in report["all311_inventory_comparisons"]} ==
                {"f32", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "mixed"},
                "missing public quality variant")
        return (report["complete"] is True and report["mixed_budget_audit_pending"] is False
                and all(r["all311_inventory_entries_equal_prior_d899"] is True
                        for r in report["all311_inventory_comparisons"])
                and report["mixed_budget_audit"]["selected_bytes"] <= report["mixed_budget_audit"]["budget_bytes"]
                and report["mixed_budget_audit"]["package_parity"] is True
                and report["mixed_budget_audit"]["negative_budget_and_frontier_logs_verified"] is True)
    if name in {"awq", "gptq", "autoround"}:
        require(report["source_tensors"] == 311 and report["projection_payloads_verified"] == 196
                and len(report["KL"]) == len(report["top10"]) == 6,
                f"incomplete {name} coverage")
        if name == "awq":
            require(report["original831_rows_40_grid_4bits_32group_six_holdouts_preserved"] is True,
                    "AWQ original parameters changed")
        else:
            require(report["calibration_rows"] == 319, "calibration row count changed")
            if name == "gptq":
                require(report["damping"] == .01 and report["activation_order"] is False,
                        "GPTQ original parameters changed")
            else:
                require(report["iterations"] == 32 and report["optimizer_threads"] == 4,
                        "AutoRound original parameters changed")
        return (report["passed"] is True and report["single_package_snapshots"] == 2
                and report["budget_rejections"] == 2
                and all(0 <= k <= .5 for k in report["KL"])
                and all(k >= 6 for k in report["top10"]))
    if name == "model_smoke":
        scope = report["scope"]
        require(scope["scope"] == "smoke" and scope["native_qif_combinations"] == 18
                and scope["sequence_prompt_tokens"]["long_prefill"] == 256
                and scope["source_commit"] == report["head"]
                and scope["source_revision"] == "c1899de289a04d12100db370d81485cdf75e47ca",
                "main smoke is not full acceptance")
        return report["passed"] is True and scope["passed"] is True
    if name == "k_numerics":
        rows = report["numeric"]
        require({Path(r["file"]).name for r in rows} ==
                {"q4_k-quality.json", "q5_k-quality.json", "q6_k-quality.json"},
                "missing K format")
        require(len(rows) == 3 and all(
            "Scalar" in r["ISAs"] and set(r["ISAs"]) <= {"Scalar", "Avx2", "Avx512"}
            and r["rows"] == 4 * len(set(r["ISAs"])) for r in rows), "incomplete K numerics")
        return (report["passed"] is True and report["full15_19_152_scope_verified"] is True
                and all(r["max_logit_error"] == r["max_kv_error"] == 0 for r in rows))
    if name == "memory_service":
        m, s = report["memory"], report["service"]
        require(m["records"] == 8 and s["seconds"] >= 300, "incomplete memory/service review")
        return (report["passed"] is True and m["all_peak_below_unpadded_plan"] is True
                and m["retained_payload_exact"] is True and s["stream_reload_order_verified"] is True)
    if name == "f16_kv":
        require(report["numeric_records_verified"] == 4 and report["raw_processes_verified"] == 9,
                "incomplete F16 KV review")
        return report["passed"] is True
    raise ValueError("unknown required review")


def summarize(manifest_path, repository):
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    require(manifest["schema_version"] == 1, "unsupported inventory version")
    require(manifest["model_id"] == "Qwen/Qwen3-0.6B" and
            manifest["source_revision"] == "c1899de289a04d12100db370d81485cdf75e47ca",
            "wrong checkpoint scope")
    snapshot = read_evidence(base, manifest["execution_source"])
    commits = [snapshot["commit"], *snapshot["equivalent_model_commits"]]
    require(all(re.fullmatch(r"[0-9a-f]{40}", c) for c in commits), "invalid source commit")
    verify_execution_source(repository, snapshot)
    items = manifest["required"]
    require(len(items) == len(REQUIRED) and {i["id"] for i in items} == REQUIRED,
            "missing, duplicate or unexpected required evidence")
    results = []
    for item in items:
        require("result" not in item and "disposition" not in item,
                "required outcomes must be derived, not skipped or deferred")
        require(isinstance(item["scope"], str) and item["scope"].strip(), "missing evidence scope")
        report = read_evidence(base, item)
        require(report["head"] == item["source_commit"] and report["head"] in commits,
                f"wrong source: {item['id']}")
        results.append({"id": item["id"], "source_commit": report["head"],
                        "result": "passed" if reviewed_passed(item["id"], report) else "failed",
                        "scope": item["scope"], "review_sha256": item["sha256"]})
    observations = manifest["observations"]
    require(len(observations) == len(OBSERVATIONS)
            and {i["id"] for i in observations} == OBSERVATIONS,
            "missing, duplicate or unexpected observations")
    observed = []
    for item in observations:
        report = read_evidence(base, item)
        require(report["head"] == item["source_commit"], "observation source mismatch")
        name = item["id"]
        if name == "attention_performance":
            require(report["qualified_to_merge"] is False and report["run_outcomes"]["matrix"] == "failure"
                    and item["disposition"] == "deferred" and item["reason"].strip(),
                    "attention failure/deferral was not preserved")
            result = "failed"
        elif name == "legacy_gptq":
            require(report["original_outcome"] == "failure" and
                    report["outside_current_Qwen3_checkpoint_scope"] is True and
                    item["disposition"] == "outside_scope", "legacy failure was not preserved")
            result = "failed"
        else:
            require(report["cpu_matrix_not_executed"] is True and
                    item["disposition"] == "informational", "main CPU matrix was not executed")
            result = "not_executed"
        observed.append({"id": name, "source_commit": report["head"], "result": result,
                         "disposition": item["disposition"], "reason": item["reason"],
                         "review_sha256": item["sha256"]})
    return {"schema_version": 1, "inventory_valid": True, "model_id": manifest["model_id"],
            "model_source_commit": snapshot["commit"], "execution_source_matches": True,
            "required_review_outcomes": "passed" if all(r["result"] == "passed" for r in results) else "failed",
            "required": results, "observations": observed,
            "all_recorded_checks_passed": False,
            "limits": "Offline inventory of already audited evidence. No new model execution or remote authenticity proof. Current delivery PR/main CI must be reviewed separately. Smoke, full and producer source identities are not interchangeable."}


def candidate_status(repository, snapshot):
    paths = subprocess.check_output(
        ["git", "-C", str(repository), "ls-files", "--", *SOURCE_ROOTS], text=True,
    ).splitlines()
    original = snapshot["files"]
    changed = sorted(set(paths).symmetric_difference(original) | {
        p for p in paths if not (repository / p).is_file() or digest(repository / p) != original.get(p)
    })
    head = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    return {"source_commit": head, "changed_files": changed,
            "matches_historical_source": not changed, "real_model_acceptance": "not_verified",
            "required_reruns": ["Qwen3 full", "calibration", "public quality", "memory", "F16 KV", "service", "workload"] if changed else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--candidate", type=Path, help="report differences separately from the pinned checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Do not overwrite the inventory or its evidence with a generated report.
    protected = args.manifest.resolve().parent
    if args.output.resolve().is_relative_to(protected):
        parser.error("output must be outside the evidence inventory directory")
    try:
        report = summarize(args.manifest, args.repository)
        if args.candidate:
            snapshot = read_evidence(args.manifest.parent, json.loads(args.manifest.read_text())["execution_source"])
            report["candidate"] = candidate_status(args.candidate, snapshot)
            print(json.dumps(report["candidate"]))
        code = 0 if report["required_review_outcomes"] == "passed" else 1
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        report = {"inventory_valid": False, "required_review_outcomes": "not_verified", "error": str(error)}
        code = 2
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ["inventory_valid", "required_review_outcomes"]}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
