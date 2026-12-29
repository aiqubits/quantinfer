"""Pinned CPU HTTP comparison on the pinned Q4_0 GGUF, with no prompt reuse."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import http.client
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time

from llama_compare import (FIXTURE, LLAMA, verified_integer, verified_vnni,
                           verify_avx2_reference, verify_avx512_reference)
from workload import cpu_counters, cpu_location, digest, host_report, physical_cpus, steal_fraction

COUNT = 8
REQUESTS = 4
PAIRS = 5
NAMES = ("llama", "quantinfer")


PROFILES = ("short", "long", "dual", "dual-long")


def placement(profile, cores):
    if profile not in PROFILES:
        raise ValueError("unknown service profile")
    threads = 2 if profile.startswith("dual") else 1
    chosen = cores[:threads + 1]
    if len(set(chosen)) != threads + 1:
        raise ValueError(f"need {threads} service cores and a separate load-generator core")
    return chosen[:-1], chosen[-1]


def workload(profile):
    if profile.endswith("long"):
        return 2304, (FIXTURE["LONG_PATTERN"] * 256,)
    return 512, (FIXTURE["SHORT"], FIXTURE["LONG_PATTERN"] * 32)


def reference_features(server):
    """Use the CLI probe only when it links the same CPU backend as llama-server."""
    server = server.resolve(strict=True)
    probe = server.with_name("probe").resolve(strict=True)

    def backend(binary):
        lines = subprocess.check_output(["ldd", binary], text=True, timeout=30).splitlines()
        paths = [fields[2] for line in lines if len(fields := line.split()) >= 3
                 and fields[0].startswith("libggml-cpu.so") and fields[1] == "=>"]
        if len(paths) != 1 or not Path(paths[0]).is_absolute():
            raise ValueError("expected one shared llama.cpp CPU backend")
        return Path(paths[0]).resolve(strict=True)

    if backend(server) != backend(probe):
        raise ValueError("llama-server and the feature probe use different CPU backends")
    return subprocess.check_output([probe, "--cpu-features"], text=True, timeout=30).strip()


def verify_isa(isa, mode, features):
    if isa is None and features is None:
        return
    if mode != "strict" or isa not in ("avx2", "avx512") or not isinstance(features, str):
        raise ValueError("pinned HTTP comparisons require strict Q4 and reference CPU features")
    (verify_avx2_reference if isa == "avx2" else verify_avx512_reference)(features)


def command(name, binary, model, port, mode="strict", threads=1, context=512, online=False, cpu_isa=None):
    if cpu_isa is not None and (mode != "strict" or cpu_isa not in ("avx2", "avx512")):
        raise ValueError("expected a strict AVX2 or AVX-512 comparison")
    if name == "llama":
        return [binary, "--model", model, "--host", "127.0.0.1", "--port", str(port),
                "--threads", str(threads), "--threads-batch", str(threads), "--n-gpu-layers", "0",
                "--parallel", str(REQUESTS), "--ctx-size", str(context * REQUESTS), "--load-mode", "none",
                "--cache-type-k", "f32", "--cache-type-v", "f32",
                "--batch-size", "128", "--ubatch-size", "128", "--cont-batching",
                "--no-cache-prompt", "--cache-ram", "0", "--no-webui"]
    flags = {"q8_vnni": "--q4-activation-q8", "q8_avx2": "--q4-activation-q8-avx2"}
    if mode != "strict" and mode not in flags:
        raise ValueError("unsupported service activation mode")
    activation = [flags[mode], "qwen3"] if mode in flags else []
    if cpu_isa:
        activation += ["--cpu-isa", cpu_isa]
    if online:
        if mode == "strict":
            raise ValueError("online service comparison requires paired Q4_0 integer quality")
        activation += ["--online-attention", "qwen3"]
    # Four 2304-token F32 slots alone consume 2016 MiB in Qwen3-0.6B.
    budget = ["--kv-budget-bytes", str(3 << 30)] if context > 512 else []
    return [binary, "--model", f"qwen3={model}", *activation, "--bind", f"127.0.0.1:{port}",
            "--threads", str(threads), "--context-length", str(context), *budget,
            "--kv-cache-dtype", "f32", "--max-requests", str(REQUESTS),
            "--max-batch-sequences", "4", "--max-batch-tokens", "128",
            "--requests-per-second", "10000", "--request-timeout-ms", "600000" if context > 512 else "180000"]


def check_affinity(process, cpus, verify_pool=False, *, pool_ticks=None):
    if process.poll() is not None:
        raise RuntimeError("service exited during the comparison")
    workers = pool_workers = 0
    for thread in Path(f"/proc/{process.pid}/task").iterdir():
        try:
            mask = os.sched_getaffinity(int(thread.name))
            is_worker = (thread / "comm").read_text().startswith("quantinfer-cpu-")
            if is_worker and pool_ticks is not None:
                # The comm field may itself contain spaces or parentheses.
                # After it, field 3 is state and fields 14/15 are utime/stime.
                fields = (thread / "stat").read_text().rsplit(")", 1)[1].split()
                pool_ticks[thread.name] = int(fields[11]) + int(fields[12])
        except (ProcessLookupError, FileNotFoundError):
            continue
        if mask != set(cpus):
            raise ValueError(f"service worker escaped CPUs {cpus}: {mask}")
        workers += 1
        pool_workers += is_worker
    if verify_pool and pool_workers != len(cpus):
        raise ValueError(f"expected {len(cpus)} CPU inference workers, found {pool_workers}")
    if not workers:
        raise ValueError("no service CPU placement evidence")
    return workers


@contextmanager
def launch(args, name, cpus, context, mode="strict", online=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = command(name, getattr(args, name), args.model, port, mode, len(cpus), context, online, args.cpu_isa)
    path = "/health" if name == "llama" else "/healthz"
    with (args.output / f"{name}.log").open("w") as log:
        process = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), *cmd], stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and process.poll() is None:
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                client.request("GET", path)
                response = client.getresponse()
                if response.status == 200 and json.loads(response.read())["status"] == "ok":
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                client.close()
            time.sleep(.1)
        else:
            raise RuntimeError(f"{name} did not start, inspect {name}.log")
        check_affinity(process, cpus)
        yield port, process
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise


def suppression_ids(settings):
    # At the pinned revision ignore_eos inserts -INFINITY for every EOG ID.
    # nlohmann/json serializes those non-finite biases as null. No other
    # logit biases are requested by this benchmark.
    biases = settings.get("logit_bias")
    if (settings.get("ignore_eos") is not True or not isinstance(biases, list) or not biases
            or any(not isinstance(b, dict) or b.get("bias", 0) is not None
                   or type(b.get("token")) is not int or b["token"] < 0 for b in biases)):
        raise ValueError("missing or invalid reference EOG suppression")
    return sorted({entry["token"] for entry in biases})


def payload(name, prompt, suppressed=None):
    if name == "llama":
        return "/completion", dict(prompt=prompt, stream=True, temperature=0, n_predict=COUNT,
                                    cache_prompt=False, return_tokens=True, ignore_eos=True)
    if not suppressed:
        raise ValueError("run the reference warm-up before QuantInfer")
    return "/v1/generate", dict(suppress_token_ids=suppressed, model="qwen3", tokens=prompt, max_new_tokens=COUNT,
                                temperature=0, stream=True, ignore_eos=True)


def consume(name, lines, prompt_length, suppressed=None):
    tokens, arrivals = [], []
    done = False
    request_id = None
    for elapsed, line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        if "error" in event or done:
            raise ValueError(f"{name} stream error or data after finish")
        if name == "llama":
            ids = event["tokens"]
            done = event["stop"]
            if done:
                actual = suppression_ids(event.get("generation_settings", {}))
                if suppressed is not None and actual != suppressed:
                    raise ValueError("reference EOG suppression changed")
                suppressed = actual
                # tokens_cached also counts newly decoded tokens in this revision.
                timing = event["timings"]
                if (event["tokens_evaluated"] != prompt_length or event["tokens_predicted"] != COUNT
                        or event["truncated"] or event["stop_type"] != "limit"
                        or timing["cache_n"] != 0 or timing["prompt_n"] != prompt_length):
                    raise ValueError("reference prompt reused, truncated or changed")
        else:
            if request_id is not None and request_id != event["request_id"]:
                raise ValueError("mixed stream identities")
            request_id = event["request_id"]
            ids = [event["token_id"]] if "token_id" in event else []
            if event["finish_reason"] not in (None, "length"):
                raise ValueError("unexpected QuantInfer termination")
            done = event["finish_reason"] == "length"
        if not isinstance(ids, list) or len(ids) > 1:
            raise ValueError("expected single-token SSE events")
        if ids:
            if type(ids[0]) is not int or ids[0] < 0 or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("invalid streamed token or timestamp")
            tokens.extend(ids)
            arrivals.append(elapsed)
    if (not done or len(tokens) != COUNT or arrivals != sorted(arrivals)
            or arrivals[-1] <= arrivals[0]):
        raise ValueError(f"incomplete or untimed {name} stream")
    if not suppressed or set(tokens).intersection(suppressed):
        raise ValueError("missing suppression evidence or forbidden token emitted")
    return {"tokens": tokens, "suppress_token_ids": suppressed,
            "arrival_ms": arrivals, "ttft_ms": arrivals[0],
            "tpot_ms": (arrivals[-1] - arrivals[0]) / (COUNT - 1)}


def stream(name, port, prompt, ready, suppressed):
    url, fields = payload(name, prompt, suppressed)
    body = json.dumps(fields).encode()
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=660 if len(prompt) > 512 else 240)
    try:
        ready.wait(timeout=30)
        started = time.perf_counter_ns()
        client.request("POST", url, body, {"Content-Type": "application/json"})
        sent = time.perf_counter_ns()
        response = client.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
            raise ValueError(f"{name} failed to stream: {response.status} {response.read(512)!r}")
        lines = (((time.perf_counter_ns() - started) / 1e6, line) for line in response)
        sample = consume(name, lines, len(prompt), suppressed)
        return dict(sample, start_ns=started, sent_ns=sent, end_ns=time.perf_counter_ns())
    finally:
        client.close()


def counters(port):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        client.request("GET", "/metrics")
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError("cannot verify QuantInfer batching")
        return {key.removeprefix("quantinfer_"): int(value)
                for key, value in (line.split() for line in response.read().decode().splitlines())}
    finally:
        client.close()


def check_counts(before, after, concurrency, mode="strict", *, prompt_length, online_rows=0, cpu_isa=None):
    if before.keys() != after.keys():
        raise ValueError("server metrics changed during measurement")
    delta = {k: after[k] - v for k, v in before.items()}
    if (online_rows and mode == "strict") or delta.get("online_gqa_rows_total") != online_rows:
        raise ValueError(f"unexpected online attention coverage (expected {online_rows} rows) {delta}")
    # Each standalone request executes one forward per 128-token chunk,
    # then COUNT-1 decode forwards. The final sampled token is not fed back.
    # Each batch replaces N standalone forwards with one shared projection.
    batches = delta["batched_forward_steps_total"]
    sequences = delta.get("batched_sequences_total", -1)
    chunks, tail = divmod(prompt_length, 128)
    batchable = REQUESTS * (COUNT - 1 + bool(tail))
    if (prompt_length <= 0 or concurrency not in (1, REQUESTS) or batches < 0
            or (batches > 0) != (concurrency > 1)
            or not 2 * batches <= sequences <= min(concurrency * batches, batchable)):
        raise ValueError(f"unexpected batch participation {delta}")
    # The pinned Qwen3 GGUF uses a losslessly shared BF16 vocabulary.
    # Only final prompt chunks and decode steps need a word prediction.
    # A multi-request forward projects all participating rows in one call.
    heads = REQUESTS * COUNT - sequences + batches
    if delta.get("tied_head_calls_total") != heads:
        raise ValueError(f"expected {heads} shared vocabulary projections {delta}")
    forwards = chunks * REQUESTS + batchable - sequences + batches
    panels = {"strict": "q4_strict_calls_total", "q8_vnni": "q4_vnni_calls_total", "q8_avx2": "q4_avx2_calls_total"}
    calls = forwards * 28 * 7
    if mode == "strict":
        calls -= 5 * REQUESTS * ((prompt_length - 1) // 128)
    if mode not in panels or any(delta.get(field) != (calls if key == mode else 0)
                                 for key, field in panels.items()):
        raise ValueError(f"unexpected Q4 activation dispatch for {forwards} forwards {delta}")
    # The integer AVX2 counter is independent of the width of strict projections.
    if cpu_isa is not None:
        if (mode != "strict" or cpu_isa not in ("avx2", "avx512")
                or delta.get("q4_strict_avx512_calls_total") != (calls if cpu_isa == "avx512" else 0)):
            raise ValueError(f"unexpected strict Q4 panel width for {cpu_isa} {delta}")
    if (delta["requests_total"] != REQUESTS or delta["requests_finished_total"] != REQUESTS
            or delta["requests_rejected_total"] or delta["generated_tokens_total"] != COUNT * REQUESTS):
        raise ValueError(f"unexpected completion counters {delta}")
    return delta


def measure(pool, name, service, prompt, concurrency, cpus, mode, suppressed, online=False, cpu_isa=None):
    port, process = service
    dual = name == "quantinfer" and len(cpus) > 1
    before_ticks, after_ticks = ({}, {}) if dual else (None, None)
    workers = check_affinity(process, cpus, pool_ticks=before_ticks)
    initial = counters(port) if name == "quantinfer" else None
    streams = []
    before = cpu_counters(cpus)
    start = time.perf_counter_ns()
    for _ in range(REQUESTS // concurrency):
        ready = threading.Barrier(concurrency)
        tasks = [pool.submit(stream, name, port, prompt, ready, suppressed) for _ in range(concurrency)]
        streams.extend(task.result() for task in tasks)
    end = time.perf_counter_ns()
    seconds = (end - start) / 1e9
    after = cpu_counters(cpus)
    steal = steal_fraction(before, after, cpus)
    # All 128-token chunks contain complete eight-row tiles. The tail
    # and single-token decode steps use ordered attention for each stream.
    rows = len(prompt) // 8 * 8 * 28 * REQUESTS if online else 0
    metrics = (check_counts(initial, counters(port), concurrency, mode, prompt_length=len(prompt), online_rows=rows, cpu_isa=cpu_isa)
               if initial is not None else None)
    remaining = check_affinity(process, cpus, dual, pool_ticks=after_ticks)
    return dict(start_ns=start, end_ns=end, seconds=seconds, streams=streams,
                steal_fraction=steal, workers_before=workers, metrics=metrics,
                cpu_before=before, cpu_after=after,
                workers_after=remaining, pool_ticks_before=before_ticks, pool_ticks_after=after_ticks)


def assess(samples):
    if set(samples) != set(NAMES):
        raise ValueError("both services are required")
    summary, failures = {}, []
    suppressed = None
    for name, rows in samples.items():
        if len(rows) != PAIRS + 1 or any(len(r["streams"]) != REQUESTS for r in rows):
            raise ValueError("expected one warm-up and five complete measured batches")
        for row in rows:
            for sample in row["streams"]:
                ids = sample.get("suppress_token_ids")
                if (not ids or (suppressed is not None and ids != suppressed)
                        or set(ids).intersection(sample["tokens"])):
                    raise ValueError("inconsistent EOG suppression across service samples")
                suppressed = ids
        first = rows[0]["streams"][0]["tokens"]
        if len(first) != COUNT or any(s["tokens"] != first for r in rows for s in r["streams"]):
            raise ValueError(f"{name} produced incomplete or non-deterministic tokens")
        measured = rows[1:]
        if any(not 0 <= r["steal_fraction"] <= .01 for r in measured):
            failures.append(f"{name} steal")
        times = [r["seconds"] for r in measured]
        if any(not math.isfinite(v) or v <= 0 for v in times):
            raise ValueError("invalid service timing")
        if max(times) / min(times) > 1.25:
            failures.append(f"{name} unstable batch times")
        result = {"tokens_per_second": COUNT * REQUESTS * PAIRS / sum(times), "tokens": first}
        for key in ("ttft_ms", "tpot_ms"):
            values = sorted(s[key] for r in measured for s in r["streams"])
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("invalid client latency")
            result[key + "_p95"] = values[math.ceil(.95 * len(values)) - 1]
        summary[name] = result
    if summary["llama"]["tokens"] != summary["quantinfer"]["tokens"]:
        failures.append("greedy token divergence")
    ratios = {k: summary["quantinfer"][k] / summary["llama"][k]
              for k in ("tokens_per_second", "ttft_ms_p95", "tpot_ms_p95")}
    if ratios["tokens_per_second"] < .90:
        failures.append("throughput")
    failures.extend(k for k in ("ttft_ms_p95", "tpot_ms_p95") if ratios[k] > 1.15)
    return dict(summary=summary, quantinfer_over_llama=ratios, failures=failures, passed=not failures)


def check_windows(samples, concurrency, previous_end):
    """Replay client windows on one monotonic clock, including the warm-up."""
    for pair in range(PAIRS + 1):
        for name in (NAMES if pair % 2 == 0 else reversed(NAMES)):
            batch = samples[name][pair]
            start, end = batch.get("start_ns"), batch.get("end_ns")
            if (type(start) is not int or type(end) is not int or not previous_end <= start < end
                    or batch["seconds"] != (end - start) / 1e9):
                raise ValueError("invalid or out-of-order service batch window")
            previous_end = end
            last_finish = start
            for sample in batch["streams"]:
                begin, sent, finish = (sample.get(k) for k in ("start_ns", "sent_ns", "end_ns"))
                times = sample["arrival_ms"]
                if (any(type(v) is not int for v in (begin, sent, finish))
                        or not start <= begin <= sent < finish <= end
                        or (sent - begin) / 1e6 > times[0] or times[-1] > (finish - begin) / 1e6):
                    raise ValueError("invalid service stream window")
                if concurrency == 1 and begin < last_finish:
                    raise ValueError("overlapping serial service streams")
                last_finish = finish
            if concurrency == REQUESTS:
                # All requests must have been sent before any stream delivered
                # its last token. A lingering HTTP connection is insufficient.
                latest = max(s["sent_ns"] for s in batch["streams"])
                if any((latest - s["start_ns"]) / 1e6 >= s["arrival_ms"][-1] for s in batch["streams"]):
                    raise ValueError("concurrent service streams did not overlap")
    return previous_end


def check_dual_placement(host, selected):
    """Replay the same-package, one-logical-CPU-per-core selection."""
    locations = host.get("cpu_locations")
    if (host.get("affinity") != selected or not isinstance(locations, list)
            or len(locations) != len(selected)):
        raise ValueError("missing dual service CPU placement")
    cores = set()
    for cpu, location in zip(selected, locations):
        if (not isinstance(location, dict)
                or any(type(location.get(k)) is not int or location[k] < 0
                       for k in ("cpu", "package", "core"))
                or location["cpu"] != cpu or location["core"] in cores
                or location["package"] != locations[0]["package"]
                or not isinstance(location.get("node"), str) or not location["node"]
                or location["node"] != locations[0]["node"]):
            raise ValueError("inconsistent dual service CPU topology")
        cores.add(location["core"])


def check_pool_progress(batch, threads, previous):
    """Require CPU work from each persistent inference worker, outside HTTP timing."""
    before, after = batch.get("pool_ticks_before"), batch.get("pool_ticks_after")
    for ticks, count in ((before, batch["workers_before"]), (after, batch["workers_after"])):
        if (not isinstance(ticks, dict) or type(count) is not int or count < len(ticks)
                or any(not isinstance(tid, str) or not tid.isascii() or not tid.isdecimal()
                       or tid.startswith("0") or type(value) is not int or value < 0
                       for tid, value in ticks.items())):
            raise ValueError("invalid inference worker CPU counters")
    # The first warm-up may create the pool. The same workers must then
    # survive the alternating reference batches and subsequent workloads.
    if (len(after) != threads or not before.keys() <= after.keys()
            or (previous is not None and (before.keys() != previous.keys()
                or any(before[tid] < value for tid, value in previous.items())))
            or any(value <= before.get(tid, 0) for tid, value in after.items())):
        raise ValueError("missing CPU progress from the requested inference pool")
    return after


def finalize(report, *, require_isa=None):
    """Recompute the HTTP gate from every raw stream, including dispatch on warm-ups."""
    report["accepted"] = False
    profile = report["profile"]
    cpus, driver = report["server_cpus"], report["client_cpu"]
    if (placement(profile, [*cpus, driver]) != (cpus, driver)
            or report["llama_revision"] != LLAMA or report["measured_pairs"] != PAIRS
            or "error" in report):
        raise ValueError("invalid service configuration or incomplete run")
    if len(cpus) > 1:
        check_dual_placement(report.get("host", {}), [*cpus, driver])
    context, prompts = workload(profile)
    matrix = [(prompt, n) for prompt in prompts for n in (1, REQUESTS)]
    cases = report["cases"]
    if (report["context_per_slot"] != context
            or [(c["prompt"], c["concurrency"]) for c in cases] != matrix):
        raise ValueError("incomplete or unexpected service workload matrix")
    mode = report["activation"]["mode"]
    cpu_isa = report.get("cpu_isa")
    if require_isa is not None and require_isa != cpu_isa:
        raise ValueError("missing or unexpected HTTP CPU ISA")
    verify_isa(cpu_isa, mode, report.get("llama_cpu_features"))
    online = report["activation"].get("online_attention", False)
    suppressed = report["suppress_token_ids"]
    previous_end = 0
    previous_pool = None
    for case, (prompt, concurrency) in zip(cases, matrix):
        rows = len(prompt) // 8 * 8 * 28 * REQUESTS if online else 0
        samples = case["samples"]
        if assess(samples) != case["gate"]:
            raise ValueError("stored service gate disagrees with samples")
        for name, batches in samples.items():
            for batch in batches:
                if (min(batch["workers_before"], batch["workers_after"]) <= 0
                        or not math.isfinite(batch["seconds"]) or batch["seconds"] <= 0
                        or batch["steal_fraction"] != steal_fraction(batch.get("cpu_before"), batch.get("cpu_after"), cpus)):
                    raise ValueError("invalid service batch evidence")
                if name == "quantinfer":
                    if len(cpus) > 1:
                        previous_pool = check_pool_progress(batch, len(cpus), previous_pool)
                    delta = batch["metrics"]
                    if delta.get("paged_gqa_rows_total") != 0:
                        raise ValueError("expected contiguous service attention")
                    check_counts(dict.fromkeys(delta, 0), delta, concurrency, mode,
                                 prompt_length=len(prompt), online_rows=rows, cpu_isa=cpu_isa)
                for sample in batch["streams"]:
                    times = sample["arrival_ms"]
                    if (sample["suppress_token_ids"] != suppressed or not suppressed
                            or any(type(t) is not int or t < 0 for t in [*sample["tokens"], *suppressed])
                            or len(times) != COUNT or times != sorted(times)
                            or any(not math.isfinite(t) or t <= 0 for t in times)
                            or not times[0] < times[-1] <= batch["seconds"] * 1000
                            or times[0] != sample["ttft_ms"]
                            or (times[-1] - times[0]) / (COUNT - 1) != sample["tpot_ms"]):
                        raise ValueError("invalid service stream evidence or latency")
        previous_end = check_windows(samples, concurrency, previous_end)
    report["accepted"] = all(case["gate"]["passed"] for case in cases)


def median_longest_gap(batches):
    """Median of each measured batch's longest gap within any single stream, in ms."""
    return statistics.median(
        max(b - a for stream in batch["streams"]
            for a, b in zip(stream["arrival_ms"], stream["arrival_ms"][1:]))
        for batch in batches[1:]
    )


def service_table(report):
    width = f", {report['cpu_isa']}" if report.get("cpu_isa") else ""
    lines = [f"### HTTP service ({report['profile']}, {report['activation']['mode']}{width})",
             "", "QuantInfer / llama.cpp. Throughput ≥ 0.90, p95 latency ≤ 1.15.",
             "", "| Input | Streams | Tokens/s | TTFT p95 | TPOT p95 | Result |",
             "| ---: | ---: | ---: | ---: | ---: | --- |"]
    for case in report["cases"]:
        gate = case["gate"]
        ratio = gate["quantinfer_over_llama"]
        result = ", ".join(gate["failures"]) or "pass"
        lines.append(f"| {len(case['prompt'])} | {case['concurrency']} | {ratio['tokens_per_second']:.3f} "
                     f"| {ratio['ttft_ms_p95']:.3f} | {ratio['tpot_ms_p95']:.3f} | {result} |")
    lines.extend(["", "Median longest gap between tokens in each measured batch, in ms (diagnostic only).",
                  "", "| Input | Streams | llama.cpp | QuantInfer |", "| ---: | ---: | ---: | ---: |"])
    for case in report["cases"]:
        samples = case["samples"]
        lines.append(f"| {len(case['prompt'])} | {case['concurrency']} "
                     f"| {median_longest_gap(samples['llama']):.2f} "
                     f"| {median_longest_gap(samples['quantinfer']):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*NAMES, "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    quality = parser.add_mutually_exclusive_group()
    quality.add_argument("--vnni-quality", type=Path, help="paired calibrated VNNI Q4_0 quality evidence")
    quality.add_argument("--avx2-quality", type=Path, help="paired calibrated AVX2 Q4_0 quality evidence")
    quality.add_argument("--cpu-isa", choices=("avx2", "avx512"),
                         help="pin strict Q4 and check a same-build probe beside llama-server")
    parser.add_argument("--profile", choices=PROFILES, default="short")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    cpus, driver = placement(args.profile, physical_cpus())
    context, prompts = workload(args.profile)
    report = dict(source_commit=os.environ.get("GITHUB_SHA"), llama_revision=LLAMA,
                  gguf_sha256=digest(args.model), driver_sha256=digest(__file__),
                  binary_sha256={k: digest(getattr(args, k)) for k in NAMES},
                  host=host_report([*cpus, driver]), server_cpu=cpus[0] if len(cpus) == 1 else None,
                  server_cpus=cpus, client_cpu=driver, profile=args.profile, context_per_slot=context,
                  measured_pairs=PAIRS, cases=[], accepted=False)
    if len(cpus) > 1:
        report["host"]["cpu_locations"] = [cpu_location(cpu) for cpu in (*cpus, driver)]
        check_dual_placement(report["host"], [*cpus, driver])
    path = args.output / "service.json"
    original = os.sched_getaffinity(0)
    try:
        directory = args.avx2_quality or args.vnni_quality
        verify = verified_integer if args.avx2_quality else verified_vnni
        report["activation"] = (verify(directory, report["source_commit"], report["gguf_sha256"], "q4_0")
                                if directory else {"mode": "strict"})
        mode = report["activation"]["mode"]
        online = report["activation"].get("online_attention", False)
        if args.cpu_isa:
            report.update(cpu_isa=args.cpu_isa, llama_cpu_features=reference_features(args.llama))
            verify_isa(args.cpu_isa, mode, report["llama_cpu_features"])
        with ExitStack() as stack:
            services = {key: stack.enter_context(launch(args, key, cpus, context, mode, online)) for key in NAMES}
            os.sched_setaffinity(0, [driver])
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=REQUESTS))
            suppressed = None
            for prompt in prompts:
                for concurrency in (1, 4):
                    samples = {key: [] for key in NAMES}
                    for pair in range(PAIRS + 1):
                        for name in (NAMES if pair % 2 == 0 else reversed(NAMES)):
                            samples[name].append(measure(pool, name, services[name], prompt, concurrency, cpus,
                                                         mode, suppressed, online, args.cpu_isa))
                            if suppressed is None:
                                # First batch is the reference warm-up, before any timed pairs.
                                suppressed = samples["llama"][0]["streams"][0]["suppress_token_ids"]
                                report["suppress_token_ids"] = suppressed
                    gate = assess(samples)
                    print(len(prompt), concurrency, gate, flush=True)
                    report["cases"].append(dict(prompt=prompt, concurrency=concurrency,
                                                 samples=samples, gate=gate))
                    path.write_text(json.dumps(report, indent=2, allow_nan=False))
        if report["gguf_sha256"] != digest(args.model):
            raise ValueError("GGUF changed during service measurement")
        finalize(report, require_isa=args.cpu_isa)
        if path_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(path_summary).open("a") as summary:
                summary.write(service_table(report))
    except Exception as error:
        report["accepted"] = False
        report["error"] = f"{type(error).__name__} {error}"
        raise
    finally:
        os.sched_setaffinity(0, original)
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
    if not report["accepted"]:
        raise SystemExit("service comparison failed, see service.json")


if __name__ == "__main__":
    main()
