"""Freeze official-template token inputs for pinned Qwen3 calibrated workflows."""
import argparse
import hashlib
import json
from pathlib import Path

import transformers
from transformers import AutoTokenizer


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("source_artifact", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).parents[2]
    manifest = json.loads((repo / "model-zoo/manifests/qwen3-0.6b.json").read_text())
    for record in [*manifest["artifacts"], manifest["weights"]]:
        assert digest(args.model_dir / record["path"]) == record["sha256"], record["path"]
    assert transformers.__version__ == "4.57.6"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"source_revision": manifest["source_revision"],
              "source_artifact_sha256": digest(args.source_artifact),
              "transformers": transformers.__version__, "maximum_context": 96,
              "quality_thresholds": {"maximum_kl": 0.5, "minimum_top10_overlap": 6}}
    token_sets = []
    for split, count in [("calibration", 13), ("holdout", 6)]:
        source = repo / "tests/fixtures/qwen3-calibration" / f"{split}.jsonl"
        entries = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        assert len(entries) == count
        tokens = [tokenizer.apply_chat_template(
            entry["messages"], tokenize=True, add_generation_prompt=True,
            enable_thinking=entry.get("enable_thinking", False),
        ) for entry in entries]
        assert all(0 < len(row) <= 88 for row in tokens)
        token_sets.append({tuple(row) for row in tokens})
        output = args.output_dir / f"{split}-tokens.jsonl"
        with output.open("x") as target:
            for row in tokens:
                target.write(json.dumps({"tokens": row}, separators=(",", ":")) + "\n")
        report[split] = {"fixture_sha256": digest(source), "tokens_sha256": digest(output),
                         "prompts": count, "rows": sum(map(len, tokens)),
                         "lengths": list(map(len, tokens))}
    assert token_sets[0].isdisjoint(token_sets[1])
    # Preserve the original 13/6 development fixtures. AWQ additionally uses
    # a public calibration cohort selected independently of these holdouts.
    extra_path = repo / "tests/fixtures/qwen3-calibration/wikitext-validation-512.json"
    extra = json.loads(extra_path.read_text())
    assert extra["model_source_revision"] == manifest["source_revision"]
    assert extra["tokenizer_sha256"] == next(r["sha256"] for r in manifest["artifacts"] if r["path"] == "tokenizer.json")
    rows = extra["rows"]
    assert len(rows) == 8 and all(len(row) == 64 for row in rows)
    assert all(isinstance(token,int) and 0 <= token < len(tokenizer) for row in rows for token in row)
    assert {tuple(row) for row in rows}.isdisjoint(token_sets[1])
    original = [json.loads(line)["tokens"] for line in (args.output_dir / "calibration-tokens.jsonl").read_text().splitlines()]
    combined = original + rows
    output = args.output_dir / "awq_calibration-tokens.jsonl"
    with output.open("x") as target:
        for row in combined:
            target.write(json.dumps({"tokens":row},separators=(",", ":")) + "\n")
    report["awq_calibration"] = {"original_fixture_sha256":report["calibration"]["fixture_sha256"],
        "extra_fixture_sha256":digest(extra_path),"extra_source_sha256":extra["source_sha256"],
        "tokens_sha256":digest(output),"prompts":len(combined),"rows":sum(map(len,combined)),"lengths":list(map(len,combined))}
    with (args.output_dir / "preparation.json").open("x") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
