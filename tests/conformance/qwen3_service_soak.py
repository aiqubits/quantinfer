"""Bounded Qwen3 CPU service soak and registry reload across an active stream."""
import argparse
from contextlib import ExitStack
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

import numa_imc
import numa_service
from http_smoke import request, server
from qwen3_http_chat import metrics


EOS_OVERRIDE = 151935
CASE_NAMES = ("english", "chinese_history", "thinking")
PAGE_SIZES = (0, 16, 32, 64)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def memory(process):
    status = Path(f"/proc/{process.pid}/status")
    result = {}
    for line in status.read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "VmHWM", "Threads"):
            result[name] = int(value.split()[0])
    return result


def cli_tokens(args, prompt, count, context, samples, label):
    result = subprocess.run([
        args.cli, "generate", "--backend", "cpu", "--input", str(args.model),
        "--tokens", ",".join(map(str, prompt)), "--max-new-tokens", str(count),
        "--max-sequence-length", str(context), "--eos-token-id", str(EOS_OVERRIDE),
    ], capture_output=True, text=True, timeout=600)
    (samples / f"{label}-cli.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    values = [json.loads(line.partition("=")[2]) for line in result.stdout.splitlines()
              if line.startswith("generated_tokens=")]
    assert len(values) == 1 and len(values[0]) == count, values
    return values[0]


def body(model, prompt, count):
    return {"model": model, "tokens": prompt, "max_new_tokens": count,
            "eos_token_id": EOS_OVERRIDE}


def stream(base, payload, first=None, disconnect=False):
    query = urllib.request.Request(base + "/v1/generate",
                                   data=json.dumps({**payload, "stream": True}).encode(),
                                   headers={"Content-Type": "application/json"})
    started = time.monotonic()
    events = []
    with urllib.request.urlopen(query, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            arrived = time.monotonic()
            if not events:
                first_token = arrived
            events.append(event)
            if first is not None:
                first.set()
            if disconnect:
                break
    assert events
    assert len({event["request_id"] for event in events}) == 1
    return {"tokens": [event["token_id"] for event in events],
            "ttft_ms": (first_token - started) * 1000,
            "tpot_ms": (arrived - first_token) * 1000 / max(1, len(events) - 1), "duration_ms": (time.monotonic() - started) * 1000,
            "request_id": events[0]["request_id"], "finished_at": time.monotonic(),
            "finish_reason": events[-1].get("finish_reason")}


def wait_finished(base, count):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = metrics(base)
        if state["quantinfer_requests_finished_total"] == count:
            return state
        assert state["quantinfer_requests_finished_total"] < count, state
        time.sleep(0.05)
    raise AssertionError(f"request reservations did not drain: {state}, expected={count}")


def page_options(tokens):
    return ("--kv-page-tokens", str(tokens)) if tokens else ()


def check_dispatch(state, page_tokens, *, require_paged_rows=True):
    # The default dense and paged controls must both retain ordered attention.
    online = state.get("quantinfer_online_gqa_rows_total")
    if type(online) is not int or online != 0:
        raise ValueError("missing or unexpected online attention coverage in ordered service")
    rows = state.get("quantinfer_paged_gqa_rows_total")
    if (type(rows) is not int or rows < 0 or (not page_tokens and rows)
            or (page_tokens and require_paged_rows and not rows)):
        raise ValueError(f"unexpected paged attention coverage {rows} for page size {page_tokens}")


def validate_soak(report):
    """Check all rounds before any prefix is selected for paired timings."""
    rounds = report["rounds"]
    page = report["kv_page_tokens"]
    if type(page) is not int or page not in PAGE_SIZES:
        raise ValueError("unknown service page size")
    numa_service.delivered_tokens(report)
    if rounds < 10:
        raise ValueError("incomplete service soak")
    samples, streams = report["samples"], report["complete_streams"]
    if len(samples) != rounds or len(streams) != 2 * rounds:
        raise ValueError("incomplete service streams or rounds")
    if report["all_reservations_drained"] is not True or report["rss_gate_passed"] is not True:
        raise ValueError("service reservations or RSS check failed")

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    previous = 0
    for i, sample in enumerate(samples):
        state = sample["metrics"]
        completed = 4 * (i + 1)
        if (sample["round"] != i + 1 or state["quantinfer_requests_total"] != completed
                or state["quantinfer_requests_finished_total"] != completed
                or state["quantinfer_requests_rejected_total"] != 0):
            raise ValueError("inconsistent round or request counts")
        # Counters are cumulative. A nonzero paged count is required at
        # the end of both the timed prefix and the complete measurement.
        check_dispatch(state, page, require_paged_rows=(i + 1 == rounds))
        rows = state["quantinfer_paged_gqa_rows_total"]
        if rows < previous:
            raise ValueError("invalid paged attention counter")
        previous = rows
        seconds = sample["elapsed_seconds"]
        if not positive(seconds):
            raise ValueError("invalid service round timing")
        for index, stream in enumerate(streams[2 * i:2 * i + 2], 1):
            if stream["case"] != CASE_NAMES[(i + index) % len(CASE_NAMES)]:
                raise ValueError("unexpected service stream order")
            first, next_token, duration = (stream[k] for k in ("ttft_ms", "tpot_ms", "duration_ms"))
            if (not all(map(positive, (first, next_token, duration)))
                    or first + 7 * next_token > duration + 1e-6 or duration > seconds * 1000 + 1e-6):
                raise ValueError("invalid service stream timing")
    # The full run includes the time spent draining after each round.
    if (not positive(report["seconds"])
            or math.fsum(row["elapsed_seconds"] for row in samples) > report["seconds"] + 1e-6):
        raise ValueError("rounds exceed the service measurement window")
    # Recompute the same five-round medians used during collection.
    warm, final, limit = rss_window(samples)
    if (final > limit or (report["warm_rss_kib"], report["final_rss_kib"],
                          report["maximum_final_rss_kib"]) != (warm, final, limit)):
        raise ValueError("inconsistent service RSS evidence")


def rss_window(samples):
    rss = [sample["memory"]["VmRSS"] for sample in samples]
    if any(type(value) is not int or value <= 0 for value in rss):
        raise ValueError("invalid service RSS sample")
    warm, final = statistics.median(rss[:5]), statistics.median(rss[-5:])
    # Fixed before execution: allow 10% plus 32 MiB after five warm-up rounds.
    return warm, final, warm * 1.10 + 32 * 1024


def soak(args, cases, expected, samples, page_tokens=0, placement=None, counters=None, client=None):
    rows, seen, completed = [], set(), 0
    streams = []
    bind = ("--numa-node", str(placement[0])) if placement else ()
    cpus = placement[1] if placement else set()
    evidence = {}
    workers = None
    if client is not None:
        bind += ("--threads", str(len(cpus)))
        workers = len(cpus) if len(cpus) > 1 else 0
    service = server(args.server, "--model", f"qwen3={args.model}", "--max-requests", "4",
                     "--max-batch-sequences", "4", "--max-batch-tokens", "256",
                     "--requests-per-second", "10000", "--request-timeout-ms", "120000",
                     *page_options(page_tokens), *bind)
    with numa_service.launch_isolated(service, cpus, client) as (base, process, log):
        try:
            if placement:
                node, cpus, barrier = placement
                evidence = {"node": node, "allowed_cpus": sorted(cpus),
                            "startup": numa_service.snapshot(process.pid, node, cpus)}
                if client is not None:
                    evidence.update(client_cpu=client, service_threads=len(cpus))
                barrier.wait()
            if counters:
                before = numa_imc.snapshot(counters)
            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                while len(rows) < args.minimum_rounds or time.monotonic() - start < args.duration_seconds:
                    round_start = time.monotonic()
                    work = []
                    for index in range(4):
                        case_index = (len(rows) + index) % len(cases)
                        payload = body("qwen3", cases[case_index]["prompt_tokens"], 8)
                        if index == 0:
                            future = pool.submit(lambda p=payload: json.loads(request(base, "/v1/generate", p)))
                        else:
                            future = pool.submit(stream, base, payload, disconnect=index == 3)
                        work.append((future, case_index, index == 3))
                    for future, case_index, disconnected in work:
                        result = future.result(timeout=180)
                        assert result["request_id"] not in seen
                        seen.add(result["request_id"])
                        if disconnected:
                            assert result["tokens"] == expected[case_index][:1], result
                        else:
                            assert result["tokens"] == expected[case_index], result
                            assert result["finish_reason"] == "length", result
                        if not disconnected and "ttft_ms" in result:
                            streams.append({"case": cases[case_index]["name"], "ttft_ms": result["ttft_ms"],
                                            "duration_ms": result["duration_ms"], "tpot_ms": result["tpot_ms"]})
                        completed += 1
                    elapsed = time.monotonic() - round_start
                    state = wait_finished(base, completed)
                    if workers and not rows:
                        initial_ticks = numa_service.worker_ticks(process.pid, workers, sample_scheduler=True)
                    assert state["quantinfer_requests_total"] == completed, state
                    assert state["quantinfer_requests_rejected_total"] == 0, state
                    rows.append({"round": len(rows) + 1, "elapsed_seconds": elapsed, "memory": memory(process), "metrics": state})
                    print(f"soak_round={len(rows)} requests={completed} rss_kib={rows[-1]['memory']['VmRSS']}", flush=True)
            assert state["quantinfer_batched_forward_steps_total"] > 0, state
            check_dispatch(state, page_tokens)
            end = time.monotonic()
            active_seconds = end - start
            if counters:
                evidence["imc"] = numa_imc.bandwidth(before, numa_imc.snapshot(counters), active_seconds)
            if placement:
                evidence.update(start_monotonic=start, end_monotonic=end,
                                loaded=numa_service.snapshot(process.pid, node, cpus, workers=workers))
                if workers:
                    evidence["worker_activity"] = numa_service.worker_activity(
                        initial_ticks, numa_service.worker_ticks(process.pid, workers, sample_scheduler=True),
                        evidence["loaded"]["cpu_pool_tids"], len(rows), os.sysconf("SC_CLK_TCK"), cpus=cpus)
        finally:
            (samples / "soak-server.log").write_text(log.read_text())
    warm, final, limit = rss_window(rows)
    latency = {}
    for key in ("ttft_ms", "duration_ms", "tpot_ms"):
        values = sorted(sample[key] for sample in streams)
        latency[key] = {f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)}
    report = {
        **({"numa": evidence} if placement else {}),
        "kv_page_tokens": page_tokens, "complete_streams": streams, "client_latency": latency,
        "seconds": active_seconds, "rounds": len(rows), "requests": completed,
        "disconnects": len(rows), "concurrency": 4, "samples": rows,
        "warm_rss_kib": warm, "final_rss_kib": final, "maximum_final_rss_kib": limit,
        "all_reservations_drained": True, "rss_gate_passed": final <= limit,
    }
    validate_soak(report)
    return report


def compare_paged(dense, paged):
    # Both processes must pass the entire soak. Compare the common prefix of
    # deterministic rounds so faster runs cannot change the workload mix.
    validate_soak(dense)
    validate_soak(paged)
    count = min(dense["rounds"], paged["rounds"])
    if dense["kv_page_tokens"] != 0 or not paged["kv_page_tokens"]:
        raise ValueError("incomplete or mismatched service pair")
    rows = []
    for report in (dense, paged):
        streams = report["complete_streams"][:2 * count]
        samples = report["samples"][:count]
        check_dispatch(samples[-1]["metrics"], report["kv_page_tokens"])
        durations = [s["elapsed_seconds"] for s in samples]
        times = {key: sorted(s[key] for s in streams) for key in ("ttft_ms", "tpot_ms")}
        # Three complete 8-token requests and one disconnected after token 1.
        rows.append({"delivered_tokens_per_second": count * numa_service.TOKENS_PER_ROUND / sum(durations),
                     **{key + "_p95": values[math.ceil(0.95 * len(streams)) - 1]
                        for key, values in times.items()}})
    ratios = {key: rows[1][key] / rows[0][key] for key in rows[0]}
    passed = (ratios["delivered_tokens_per_second"] >= 0.90 and
              ratios["ttft_ms_p95"] <= 1.15 and ratios["tpot_ms_p95"] <= 1.15)
    return {"rounds": count, "dense": rows[0], "paged": rows[1], "ratios": ratios, "passed": passed}


def reload_during_stream(args, thinking, english, expected_english, samples):
    expected = cli_tokens(args, thinking["prompt_tokens"], args.reload_tokens, 1024, samples, "reload")
    with tempfile.TemporaryDirectory() as root:
        registry = Path(root) / "registry.json"
        registry.write_text(json.dumps({"qwen3": {"path": str(args.model)}}))
        with server(args.server, "--model-registry", str(registry),
                    "--max-requests", "2", "--request-timeout-ms", "180000",
                    "--requests-per-second", "10000", *page_options(args.kv_page_tokens), context_length=1024) as (base, process, log):
            def ids():
                return [entry["id"] for entry in json.loads(request(base, "/v1/models"))["data"]]

            def reload(entries, message):
                offset = len(log.read_text())
                registry.write_text(json.dumps(entries))
                process.send_signal(signal.SIGHUP)
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    if message in log.read_text()[offset:]:
                        return time.monotonic()
                    time.sleep(0.05)
                raise AssertionError(log.read_text())

            try:
                before = memory(process)
                first = threading.Event()
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    old = pool.submit(stream, base, body("qwen3", thinking["prompt_tokens"], args.reload_tokens), first)
                    assert first.wait(timeout=120), "stream never produced its first token"
                    first_at = time.monotonic()
                    failed_at = reload({"replacement": {"path": str(Path(root) / "missing.qif")}},
                                       "model registry reload failed")
                    assert ids() == ["qwen3"]
                    assert not old.done(), "stream completed before reload overlap was established"
                    assert metrics(base)["quantinfer_requests_finished_total"] == 0
                    succeeded_at = reload({"replacement": {"path": str(args.model), "revision": "2"}},
                                          "model registry reloaded")
                    during = memory(process)
                    assert ids() == ["replacement"]
                    assert not old.done(), "stream completed before the successful registry swap"
                    active_state = metrics(base)
                    assert active_state["quantinfer_requests_finished_total"] == 0, active_state
                    try:
                        request(base, "/v1/generate", body("qwen3", english["prompt_tokens"], 8))
                    except urllib.error.HTTPError as error:
                        assert error.code == 404, error.code
                    else:
                        raise AssertionError("removed model still admitted a new request")
                    new = json.loads(request(base, "/v1/generate", body("replacement", english["prompt_tokens"], 8)))
                    assert new["tokens"] == expected_english, new
                    previous = old.result(timeout=600)
                assert previous["tokens"] == expected, previous
                assert previous["finish_reason"] == "length", previous
                assert previous["request_id"] != new["request_id"]
                assert first_at <= failed_at < succeeded_at < previous["finished_at"]
                state = wait_finished(base, 2)
                check_dispatch(state, args.kv_page_tokens)
                assert state["quantinfer_generated_tokens_total"] == args.reload_tokens + 8, state
                after = memory(process)
                return {"tokens": args.reload_tokens, "first_at": first_at, "failed_reload_at": failed_at,
                        "successful_reload_at": succeeded_at, "stream_finished_at": previous["finished_at"],
                        "old_stream_bit_exact": True, "new_alias_works": True, "removed_alias_rejected": True,
                        "failed_reload_preserved_registry": True, "metrics_during_reload": active_state, "metrics": state,
                        "reload_peak_rss_kib": after["VmHWM"],
                        "memory_before": before, "memory_during": during, "memory_after": after}
            finally:
                (samples / "reload-server.log").write_text(log.read_text())


def replica_plan(nodes, threads, imc):
    allowed = numa_service.placements(nodes)
    # The socket PMU representative may be a sibling or a client CPU.
    # Resolve it against the original allowed node, before isolating workers.
    events = numa_imc.discover(allowed) if imc else {}
    if threads is None:
        return allowed, {}, events
    services, clients = numa_service.isolate_cores(allowed, threads)
    return services, clients, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=int, default=300)
    parser.add_argument("--minimum-rounds", type=int, default=10)
    parser.add_argument("--kv-page-tokens", type=int, choices=PAGE_SIZES, default=0)
    parser.add_argument("--reload-tokens", type=int, default=512)
    parser.add_argument("--numa-nodes", nargs="+", type=int,
                        help="add concurrent bound service replicas on two or more Linux NUMA nodes")
    parser.add_argument("--numa-threads", type=int,
                        help="pin N physical service cores and one separate client core per selected node")
    parser.add_argument("--numa-scaling-pairs", type=int, default=0,
                        help="compare each bound replica alone and concurrently for N pairs")
    parser.add_argument("--numa-imc-bandwidth", action="store_true",
                        help="require Intel socket-wide DRAM counters during bound replica measurements")
    args = parser.parse_args()
    if args.numa_scaling_pairs < 0:
        parser.error("--numa-scaling-pairs cannot be negative")
    if args.numa_scaling_pairs and args.numa_threads is None:
        parser.error("paired scaling requires --numa-threads to keep service and client CPUs fixed")
    if args.numa_threads is not None and not args.numa_nodes:
        parser.error("--numa-threads requires --numa-nodes")
    if args.numa_imc_bandwidth and not args.numa_nodes:
        parser.error("--numa-imc-bandwidth requires --numa-nodes")
    if args.numa_nodes:
        if platform.system() != "Linux":
            parser.error("NUMA service probes require Linux")
        try:
            numa_plan, clients, events = replica_plan(
                args.numa_nodes, args.numa_threads, args.numa_imc_bandwidth)
            if args.numa_imc_bandwidth:
                # Probe permissions and all PMUs before starting the long soak.
                with ExitStack() as stack:
                    for group in events.values():
                        numa_imc.open_counters(group, stack)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if not 1 <= args.duration_seconds <= 3600 or args.minimum_rounds < 10:
        parser.error("duration must be 1..3600 seconds and minimum-rounds at least 10")
    if not 128 <= args.reload_tokens <= 768:
        parser.error("reload-tokens must be 128..768")
    if platform.machine().lower() not in ("x86_64", "amd64") or not hasattr(signal, "SIGHUP"):
        parser.error("this acceptance profile requires x86_64 Linux with SIGHUP")
    if args.report.exists():
        parser.error("report already exists; use a new evidence destination")
    args.model = args.model.resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    samples = args.report.with_suffix(".samples")
    samples.mkdir(exist_ok=False)
    reference = json.loads(args.reference.read_text())
    assert reference["source_revision"] == "c1899de289a04d12100db370d81485cdf75e47ca"
    cases = {case["name"]: case for case in reference["cases"]}
    chosen = [cases[name] for name in CASE_NAMES]
    report = {"source_commit": os.environ.get("GITHUB_SHA"),
              "source_revision": reference["source_revision"], "artifact_sha256": digest(args.model),
              "server_sha256": digest(args.server), "cli_sha256": digest(args.cli),
              "driver_sha256": digest(__file__), "reference_sha256": digest(args.reference),
              "numa_driver_sha256": digest(numa_service.__file__),
              "http_helper_sha256": digest(Path(__file__).with_name("http_smoke.py")),
              "duration_target_seconds": args.duration_seconds, "minimum_rounds": args.minimum_rounds,
              "reload_tokens": args.reload_tokens, "eos_override": EOS_OVERRIDE,
              "platform": platform.platform(), "passed": False}
    try:
        expected = [cli_tokens(args, case["prompt_tokens"], 8, 64, samples, case["name"]) for case in chosen]
        if args.kv_page_tokens:
            baseline = samples / "dense"
            baseline.mkdir()
            report["dense_soak"] = soak(args, chosen, expected, baseline)
        report["soak"] = soak(args, chosen, expected, samples, args.kv_page_tokens)
        if args.kv_page_tokens:
            report["paged_comparison"] = compare_paged(report["dense_soak"], report["soak"])
        report["reload"] = reload_during_stream(args, cases["thinking"], cases["english"], expected[0], samples)
        if args.kv_page_tokens and not report["paged_comparison"]["passed"]:
            raise ValueError("paged service performance outside acceptance limits")
        if args.numa_nodes:
            with ExitStack() as stack:
                counters = {}
                if args.numa_imc_bandwidth:
                    report["numa_imc_sha256"] = digest(numa_imc.__file__)
                    counters = {node: numa_imc.open_counters(group, stack)
                                for node, group in events.items()}

                def run(root, placement):
                    return soak(args, chosen, expected, root, args.kv_page_tokens, placement,
                                counters.get(placement[0]), clients.get(placement[0]))

                if args.numa_scaling_pairs:
                    report["numa_scaling"] = numa_service.run_scaling(
                        numa_plan, samples, run, args.numa_scaling_pairs)
                    numa_service.verify_scaling(report["numa_scaling"], args.numa_scaling_pairs,
                                                require_imc=args.numa_imc_bandwidth)
                else:
                    report["numa_diagnostic"] = numa_service.run_replicas(numa_plan, samples, run)
        report["passed"] = True
        print("qwen3_service_soak_ok", flush=True)
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
