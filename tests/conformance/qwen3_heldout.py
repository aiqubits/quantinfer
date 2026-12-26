"""Small, versioned generation diagnostics, separate from calibration and public quality gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

from http_smoke import server

FIXTURE = Path(__file__).parents[1] / "fixtures/qwen3-heldout/v1.jsonl"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def score(case, text):
    answer = text.strip()
    if case["id"] == "tool":
        if not answer.startswith("<tool_call>") or not answer.endswith("</tool_call>"):
            return False
        try:
            answer = json.loads(answer.removeprefix("<tool_call>").removesuffix("</tool_call>"))
        except ValueError:
            return False
    return answer == case["expected"]


def evaluate(base, case):
    messages = case["messages"]
    if "padding" in case:
        pad = case["padding"]
        messages[0]["content"] = messages[0]["content"].replace("{padding}", pad["sentence"] * pad["repeat"])
    body = {"model": "candidate", "messages": messages, "temperature": 0, "enable_thinking": False,
            "max_new_tokens": 48 if "tools" in case else 12}
    if "tools" in case:
        body["tools"] = case["tools"]
    query = urllib.request.Request(base + "/v1/generate", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(query, timeout=300) as response:
        result = json.load(response)
    assert result["tokens"] and result["finish_reason"] in {"eos", "length"}
    return {"id": case["id"], "correct": score(case, result["text"]), "text": result["text"],
            "tokens": result["tokens"], "finish_reason": result["finish_reason"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    assert [case["id"] for case in cases] == ["zh", "math", "code", "chat", "tool", "long"]
    with server(args.server, "--model", f"candidate={args.model}", "--request-timeout-ms", "240000",
                "--max-batch-tokens", "128", context_length=1024) as (base, _, _):
        records = [evaluate(base, case) for case in cases]
    report = {"schema_version": 1, "source_commit": os.environ.get("GITHUB_SHA"),
              "diagnostic_only": True, "fixture_sha256": digest(FIXTURE), "driver_sha256": digest(Path(__file__)),
              "artifact_sha256": digest(args.model), "artifact_bytes": args.model.stat().st_size,
              "server_sha256": digest(args.server), "correct": sum(row["correct"] for row in records),
              "records": records}
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print(f"Exact matches {report['correct']}/{len(cases)}")


if __name__ == "__main__":
    main()
