"""Reject incomplete Qwen3 acceptance matrices and record their actual scope.

This verifies coverage of completed numerical tests; it is not a replacement
for their quality gates or the separate performance and HTTP acceptance gates.
"""
import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

VARIANTS = ("f32", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k")
CASES = {"english", "chinese_history", "thinking", "long_prefill"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_records(records, fields, expected, name):
    actual = [tuple(record[field] for field in fields) for record in records]
    require(len(actual) == len(set(actual)), f"{name}: duplicate records")
    require(set(actual) == set(expected), f"{name}: missing or unexpected records")


def verify(directory, scope, commit, manifest):
    require(scope in {"smoke", "full"}, "unknown scope")
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "expected full source commit SHA")
    digests = {}

    def read(name, revision=True):
        path = directory / name
        raw = path.read_bytes()
        report = json.loads(raw)
        require(report.get("source_commit") == commit, f"{name}: source commit mismatch")
        require(report.get("passed") is True, f"{name}: test did not complete successfully")
        if revision:
            require(report.get("source_revision") == manifest["source_revision"],
                    f"{name}: checkpoint revision mismatch")
        digests[name] = hashlib.sha256(raw).hexdigest()
        return report

    native = read("qwen3-native-qif-quality.json")
    require(native["model_id"] == manifest["model_id"], "wrong model")
    variants = VARIANTS if scope == "full" else VARIANTS[:3]
    exact_records(native["records"], ("variant", "profile", "codec"),
                  itertools.product(variants, ("single", "package"), ("none", "zstd", "lz4")),
                  "native QIF publication")
    require(all(r["tensor_count"] == 311 for r in native["records"]), "incomplete tensor inventory")

    k_quant = read("qwen3-k-quant-quality.json", revision=False)
    require(k_quant["model"] == "qwen3" and not k_quant["violations"], "K quality failed")
    exact_records(k_quant["records"], ("variant",), [(v,) for v in VARIANTS[3:]], "K quantization")
    for record in k_quant["records"]:
        hashes = record["qif_artifact_sha256"]
        require({"single/model.qif", "package/qif.json", "package/index.qifi",
                 "package/metadata.qmb"} <= hashes.keys(), "missing K QIF container comparison")
        require(any(k.startswith("package/shard-") for k in hashes), "missing K PACKAGE payload")
        require(all(re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values()), "invalid K digest")

    sequence = read("qwen3-sequence-quality.json")
    exact_records(sequence["cases"], ("case",), [(c,) for c in CASES], "independent sequences")
    lengths = {r["case"]: r["prompt_tokens"] for r in sequence["cases"]}
    long_tokens = 2048 if scope == "full" else 256
    require(lengths["long_prefill"] == long_tokens, "long sequence did not execute at required length")
    require(all(r["positions"] > 0 and len(r["kv"]) == 28 for r in sequence["cases"]),
            "missing decode positions or KV layers")

    cpu = {}
    if scope == "full":
        expected_isas = None
        for variant in VARIANTS[:3]:
            report = read(f"qwen3-{variant}-cpu-execution.json")
            rows = report["workloads"]
            isas = {r["isa"] for r in rows}
            require("Scalar" in isas and isas <= {"Scalar", "Avx2", "Avx512"}, "invalid x86 ISA coverage")
            if expected_isas is not None:
                require(isas == expected_isas, "ISA coverage differs between variants")
            expected_isas = isas
            exact_records(rows, ("isa", "requested_threads", "case"),
                          itertools.product(isas, (1, 4), ("english", "long_prefill")),
                          f"{variant} CPU execution")
            # CPU dispatch parity deliberately caps the long prompt at 256;
            # independent sequence acceptance above separately executes 2048.
            require(all(r["prompt_tokens"] == min(lengths[r["case"]], 256) and r["samples"]
                        and 1 <= r["effective_threads"] <= r["requested_threads"] for r in rows),
                    "incomplete CPU execution")
            cpu[variant] = {"records": len(rows), "isas": sorted(isas),
                            "long_prompt_tokens": 256, "requested_threads": [1, 4]}

    return {"schema_version": 1, "passed": True, "scope": scope, "source_commit": commit,
            "model_id": manifest["model_id"], "source_revision": manifest["source_revision"],
            "native_qif_combinations": len(native["records"]), "native_qif_variants": list(variants),
            "k_qif_comparisons": 6, "sequence_prompt_tokens": lengths, "cpu_execution": cpu,
            "report_sha256": digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "scope output already exists")
    manifest = json.loads((Path(__file__).parents[2] / "model-zoo/manifests/qwen3-0.6b.json").read_text())
    report = verify(args.directory, args.scope, args.commit, manifest)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
