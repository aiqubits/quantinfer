"""Verify official Qwen3 chat, concurrent SSE and invalid-input handling over HTTP."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import signal
import tempfile
import time
import urllib.error
import urllib.request

from http_smoke import request, server


def metrics(base):
    return {name: int(value) for name, value in
            (line.split() for line in request(base, "/metrics").splitlines())}


def lifecycle(binary, model, english, thinking):
    common = {"model": "qwen3", "tokens": english["prompt_tokens"], "max_new_tokens": 2}
    for option, value, status in [("--kv-budget-bytes", "1", 429),
                                  ("--request-timeout-ms", "1", 504)]:
        with server(binary, "--model", f"qwen3={model}", option, value) as (base, _, _):
            try:
                request(base, "/v1/generate", common)
            except urllib.error.HTTPError as error:
                assert error.code == status, (option, error.code)
            else:
                raise AssertionError(f"accepted request beyond {option}")
    with server(binary, "--requests-per-second", "1") as (base, _, _):
        for status in (404, 429):
            try:
                request(base, "/v1/generate", common)
            except urllib.error.HTTPError as error:
                assert error.code == status
                if status == 429:
                    assert error.headers["Retry-After"] == "1"
            else:
                raise AssertionError("rate limit was not enforced")
    with server(binary, "--model", f"qwen3={model}", "--max-requests", "1") as (base, _, _):
        payload = {"model": "qwen3", "tokens": thinking["prompt_tokens"], "max_new_tokens": 40,
                   "eos_token_id": 0, "stream": True}
        stream_request = urllib.request.Request(base + "/v1/generate", data=json.dumps(payload).encode(),
                                                headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(stream_request, timeout=30) as response:
            while True:
                line = response.readline()
                assert line, "stream ended before a token"
                if line.startswith(b"data: "):
                    assert json.loads(line[6:])["token_id"] == thinking["steps"][0]["next_token"]
                    break
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = metrics(base)
            if state["quantinfer_requests_finished_total"] == 1:
                break
            time.sleep(0.05)
        assert state["quantinfer_requests_finished_total"] == 1, state
        assert state["quantinfer_generated_tokens_total"] < 40, state
        # Admission and deterministic generation succeed after the only active
        # request disconnects, proving its scheduler/KV reservation was released.
        result = json.loads(request(base, "/v1/generate", common))
        assert result["tokens"] == [step["next_token"] for step in english["steps"]]
    if hasattr(signal, "SIGHUP"):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "registry.json"
            config.write_text(json.dumps({"qwen3": {"path": str(Path(model).resolve())}}))
            with server(binary, "--model-registry", str(config)) as (base, process, log):
                def ids():
                    return [entry["id"] for entry in json.loads(request(base, "/v1/models"))["data"]]

                def reload(entries, message):
                    start = len(log.read_text())
                    config.write_text(json.dumps(entries))
                    process.send_signal(signal.SIGHUP)
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        if message in log.read_text()[start:]:
                            return
                        time.sleep(0.05)
                    raise AssertionError(log.read_text())

                assert ids() == ["qwen3"]
                reload({"replacement": {"path": str(Path(root) / "missing.qif")}},
                       "model registry reload failed")
                assert ids() == ["qwen3"]
                assert json.loads(request(base, "/v1/generate", common))["tokens"] == [
                    step["next_token"] for step in english["steps"]]
                reload({"replacement": {"path": str(Path(model).resolve()), "revision": "2"}},
                       "model registry reloaded")
                assert ids() == ["replacement"]
                assert json.loads(request(base, "/v1/generate", {**common, "model": "replacement"}))["tokens"] == [
                    step["next_token"] for step in english["steps"]]
    return {"kv_quota": True, "deadline": True, "rate_limit": True,
            "disconnect_releases_slot_and_kv": True, "registry_reload": hasattr(signal, "SIGHUP")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lifecycle", action="store_true")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    cases = {case["name"]: case for case in reference["cases"]}
    english, chinese = cases["english"], cases["chinese_history"]

    def payload(case):
        return {"model": "qwen3", "messages": case["messages"],
                "enable_thinking": False, "max_new_tokens": len(case["steps"])}

    def expected(case):
        return [step["next_token"] for step in case["steps"]]

    with server(args.server, "--model", f"qwen3={args.model}") as (base, _, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            ordinary = executor.submit(request, base, "/v1/generate", payload(english))
            streamed = executor.submit(request, base, "/v1/generate", {**payload(chinese), "stream": True})
            result = json.loads(ordinary.result())
            events = [json.loads(line[6:]) for line in streamed.result().splitlines() if line.startswith("data: ")]
        assert result["tokens"] == expected(english), result
        assert result["finish_reason"] == "eos", result
        assert [event["token_id"] for event in events] == expected(chinese), events
        assert events[-1]["finish_reason"] == "eos", events
        assert events[-1]["request_id"] != result["request_id"]
        raw = json.loads(request(base, "/v1/generate", {
            "model": "qwen3", "tokens": english["prompt_tokens"],
            "max_new_tokens": len(english["steps"]),
        }))
        assert raw["tokens"] == result["tokens"]
        for invalid in [
            {**payload(english), "prompt": "ambiguous"},
            {"model": "qwen3", "prompt": "hello", "tools": []},
            {"model": "qwen3", "messages": []},
        ]:
            try:
                request(base, "/v1/generate", invalid)
            except urllib.error.HTTPError as error:
                assert error.code == 400, (invalid, error.code)
            else:
                raise AssertionError(f"accepted invalid chat input: {invalid}")
        state = metrics(base)
        assert state["quantinfer_batched_forward_steps_total"] > 0, state
    controls = lifecycle(args.server, args.model, english, cases["thinking"]) if args.lifecycle else None
    args.report.write_text(json.dumps({
        "model_id": reference["model_id"], "source_revision": reference["source_revision"],
        "english_tokens": result["tokens"], "chinese_tokens": expected(chinese),
        "concurrent_streaming": True, "raw_token_parity": True, "invalid_inputs_rejected": 3,
        "lifecycle": controls,
    }, indent=2) + "\n")
    print("qwen3_http_chat_ok")


if __name__ == "__main__":
    main()
