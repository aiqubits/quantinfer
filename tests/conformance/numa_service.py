"""Measure concurrent service replicas on distinct, locally available Linux NUMA nodes."""
import concurrent.futures
from contextlib import contextmanager
import math
import os
import statistics
from pathlib import Path
import threading
import time


def linux_indices(spec):
    for field in spec.split(","):
        first, dash, last = field.strip().partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise ValueError(f"invalid Linux range {field}")
        lo, hi = int(first), int(last or first)
        if hi < lo:
            raise ValueError(f"descending Linux range {field}")
        yield from range(lo, hi + 1)


def memory_nodes(status):
    for line in status.read_text().splitlines():
        if line.startswith("Mems_allowed_list:"):
            return set(linux_indices(line.partition(":")[2]))
    raise ValueError(f"missing Mems_allowed_list in {status}")


def placements(nodes, root=Path("/sys/devices/system/node"), allowed=None,
               status=Path("/proc/thread-self/status")):
    if len(nodes) < 2 or len(set(nodes)) != len(nodes) or min(nodes) < 0:
        raise ValueError("select at least two distinct NUMA nodes")
    allowed = os.sched_getaffinity(0) if allowed is None else allowed
    available = set(linux_indices((root / "has_memory").read_text())) & memory_nodes(status)
    result = {}
    used = set()
    for node in nodes:
        if node not in available:
            raise ValueError(f"NUMA node {node} has no allowed local memory")
        path = root / f"node{node}"
        cpus = {cpu for cpu in allowed if (path / f"cpu{cpu}").exists()}
        if not cpus or cpus & used:
            raise ValueError(f"NUMA node {node} has no independent CPUs in the allowed mask")
        used.update(cpus)
        result[node] = cpus
    return result


def cpu_topology(node, cpus, client, counters=None, root=Path("/sys/devices/system/cpu")):
    """Keep socket and SMT evidence for workers, driver and IMC representatives."""
    selected = {*cpus, client}
    selected.update(event["cpu"] for event, _ in counters or ())
    result = {}
    for cpu in sorted(selected):
        path = root / f"cpu{cpu}"
        if not (path / f"node{node}").is_dir():
            raise ValueError(f"CPU {cpu} no longer belongs to NUMA node {node}")
        topology = path / "topology"
        siblings = list(linux_indices((topology / "thread_siblings_list").read_text()))
        result[cpu] = {"node": node, "siblings": siblings,
                       "socket": int((topology / "physical_package_id").read_text())}
    return result


def isolate_cores(plan, threads, root=Path("/sys/devices/system/cpu")):
    """Use one logical CPU per physical core, including a separate local driver."""
    if threads <= 0:
        raise ValueError("NUMA thread count must be positive")
    services, clients, owners = {}, {}, {}
    for node, cpus in plan.items():
        cores = {}
        for cpu in sorted(cpus):
            topology = root / f"cpu{cpu}/topology"
            # Linux emits the same canonical CPU list for both SMT siblings.
            siblings = (topology / "thread_siblings_list").read_text().strip()
            if not siblings or owners.setdefault(siblings, node) != node:
                raise ValueError(f"invalid or shared physical core on node {node}")
            cores.setdefault(siblings, cpu)
        if len(cores) <= threads:
            raise ValueError(f"node {node} needs {threads} physical service cores and a client core")
        chosen = list(cores.values())
        services[node] = set(chosen[:threads])
        clients[node] = chosen[threads]
    return services, clients


@contextmanager
def launch_isolated(service, cpus, client):
    """The new server inherits the worker's mask before any model allocations."""
    if client is None:
        with service as process:
            yield process
        return
    original = os.sched_getaffinity(0)
    if client not in original or client in cpus or not cpus or not cpus <= original:
        raise ValueError("service and driver must use separate allowed CPUs")

    def bind(mask):
        # PID zero refers to this Linux thread, not the whole driver process.
        os.sched_setaffinity(0, mask)
        if os.sched_getaffinity(0) != mask:
            raise ValueError("replica CPU mask changed")

    try:
        bind(cpus)
        with service as process:
            bind({client})
            yield process
    finally:
        bind(original)


def resident_kib(numa_maps):
    # Include file-backed mappings. Shared pages can appear in several
    # replicas, so never sum these per-process observations into host RSS.
    totals, anonymous = {}, {}
    for line in numa_maps.splitlines():
        fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
        pages = {int(k[1:]): int(v) for k, v in fields.items() if k.startswith("N") and k[1:].isdigit()}
        if not pages:
            continue
        size = int(fields.get("kernelpagesize_kB", 0))
        if size <= 0 or min(pages.values()) < 0:
            raise ValueError("invalid NUMA page accounting")
        # numa_maps cannot break down a mixed VMA's anonymous pages by node.
        pure_anon = "file" not in fields and int(fields.get("anon", 0)) == sum(pages.values())
        for node, count in pages.items():
            totals[node] = totals.get(node, 0) + count * size
            if pure_anon:
                anonymous[node] = anonymous.get(node, 0) + count * size
    if not sum(totals.values()):
        raise ValueError("no resident page information")
    return totals, anonymous


def pool_assignment(pool, masks):
    """Find a possible distinct CPU for each worker, without changing affinity."""
    # Each requested CPU represents one physical core in isolate_cores.
    # Counting workers or taking a union misses overlapping restrictions.
    owners, assigned = {}, {}
    for tid in sorted(pool):
        queue, via = [tid], {}
        for worker in queue:
            for cpu in masks[worker]:
                if cpu in via:
                    continue
                via[cpu] = worker
                if cpu in owners:
                    queue.append(owners[cpu])
                    continue
                # Follow the alternating path back to the new worker.
                while cpu is not None:
                    worker = via[cpu]
                    previous = assigned.get(worker)
                    owners[cpu] = worker
                    assigned[worker] = cpu
                    cpu = previous
                break
            else:
                continue
            break
        else:
            raise ValueError("CPU pool workers cannot run on distinct service cores")
    return assigned


def snapshot(pid, node, cpus, proc=Path("/proc"), affinity=None, *, workers=None):
    task = proc / str(pid)
    affinity = os.sched_getaffinity if affinity is None else affinity
    masks, allowed_memory = {}, {}
    pool = []
    for thread in (task / "task").iterdir():
        tid = int(thread.name)
        try:
            mask = affinity(tid)
            nodes = memory_nodes(thread / "status")
            if workers is not None and (thread / "comm").read_text().startswith("quantinfer-cpu-"):
                pool.append(tid)
        except (ProcessLookupError, FileNotFoundError):
            # A short-lived request task may have exited since enumeration.
            continue
        if not mask or not mask <= cpus:
            raise ValueError(f"thread {tid} escaped node {node} with CPUs {sorted(mask)}")
        if node not in nodes:
            raise ValueError(f"thread {tid} cannot allocate on node {node}")
        allowed_memory[tid] = sorted(nodes)
        masks[tid] = sorted(mask)
    if pid not in masks or len(masks) < 2:
        raise ValueError("service leader and worker affinity required")
    if workers is not None and len(pool) != workers:
        raise ValueError(f"node {node} expected {workers} CPU pool workers, found {len(pool)}")
    memory, anonymous = resident_kib((task / "numa_maps").read_text())
    if not anonymous.get(node):
        raise ValueError(f"no resident anonymous memory on selected node {node}")
    placement = {}
    if workers is not None:
        placement = {"cpu_pool_tids": sorted(pool),
                     "possible_cpu_by_worker": pool_assignment(pool, masks)}
    return {**placement, "pid": pid, "thread_affinity": masks, "thread_mems_allowed": allowed_memory,
            "anonymous_kib_by_node": anonymous,
            "local_anonymous_fraction": anonymous[node] / sum(anonymous.values()),
            "mapped_kib_by_node": memory,
            "local_mapped_fraction": memory[node] / sum(memory.values())}


# Three complete responses and one first token from the disconnected stream.
TOKENS_PER_ROUND = 3 * 8 + 1
CASE_NAMES = ("english", "chinese_history", "thinking")
PAGE_SIZES = (0, 16, 32, 64)


def delivered_tokens(row):
    rounds = row["rounds"]
    if (type(rounds) is not int or rounds <= 0 or row["concurrency"] != 4
            or row["requests"] != rounds * 4 or row["disconnects"] != rounds):
        raise ValueError("NUMA request counts disagree with completed rounds")
    return TOKENS_PER_ROUND * rounds


def check_dispatch(state, page_tokens, *, require_paged_rows=True):
    # The default dense and paged controls must both retain ordered attention.
    online = state.get("quantinfer_online_gqa_rows_total")
    if type(online) is not int or online != 0:
        raise ValueError("missing or unexpected online attention coverage in ordered service")
    rows = state.get("quantinfer_paged_gqa_rows_total")
    if (type(rows) is not int or rows < 0 or (not page_tokens and rows)
            or (page_tokens and require_paged_rows and not rows)):
        raise ValueError(f"unexpected paged attention coverage {rows} for page size {page_tokens}")


def check_soak_prefix(report, count):
    """The measured prefix itself must contain batched inference."""
    state = report["samples"][count - 1]["metrics"]
    check_dispatch(state, report["kv_page_tokens"])
    if not state.get("quantinfer_batched_forward_steps_total"):
        raise ValueError("no batched forward steps in service measurement")


def round_work(state, previous):
    """Reconcile cumulative server counters after all four requests drained."""
    current = tuple(state.get(f"quantinfer_{key}_total") for key in
                    ("generated_tokens", "batched_forward_steps", "batched_sequences"))
    if any(type(value) is not int for value in current):
        raise ValueError("missing or invalid service work counter")
    generated, batches, sequences = (value - old for value, old in zip(current, previous))
    # The disconnected client reads one token. The server may generate
    # up to its full allowance of eight before observing the disconnect.
    if not TOKENS_PER_ROUND <= generated <= 4 * 8:
        raise ValueError("impossible generated token count for service round")
    if not 0 <= 2 * batches <= sequences <= min(4 * batches, generated):
        raise ValueError("inconsistent service batch participation")
    return current


def validate_soak(report, *, duration_seconds=1, minimum_rounds=10):
    """Check all rounds against the requested run before selecting any prefix."""
    if (type(duration_seconds) is not int or not 1 <= duration_seconds <= 3600
            or type(minimum_rounds) is not int or minimum_rounds < 10):
        raise ValueError("invalid service measurement targets")
    rounds = report["rounds"]
    page = report["kv_page_tokens"]
    if type(page) is not int or page not in PAGE_SIZES:
        raise ValueError("unknown service page size")
    delivered_tokens(report)
    if rounds < minimum_rounds:
        raise ValueError("incomplete service soak")
    samples, streams = report["samples"], report["complete_streams"]
    if len(samples) != rounds or len(streams) != 2 * rounds:
        raise ValueError("incomplete service streams or rounds")
    if report["all_reservations_drained"] is not True or report["rss_gate_passed"] is not True:
        raise ValueError("service reservations or RSS check failed")

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    previous = 0
    work = (0, 0, 0)
    for i, sample in enumerate(samples):
        state = sample["metrics"]
        completed = 4 * (i + 1)
        if (sample["round"] != i + 1 or state["quantinfer_requests_total"] != completed
                or state["quantinfer_requests_finished_total"] != completed
                or state["quantinfer_requests_rejected_total"] != 0):
            raise ValueError("inconsistent round or request counts")
        work = round_work(state, work)
        check_dispatch(state, page, require_paged_rows=False)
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
    check_soak_prefix(report, rounds)
    # The full run includes the time spent draining after each round.
    if (not positive(report["seconds"])
            or math.fsum(row["elapsed_seconds"] for row in samples) > report["seconds"] + 1e-6):
        raise ValueError("rounds exceed the service measurement window")
    if report["seconds"] < duration_seconds:
        raise ValueError("service soak shorter than requested duration")
    if report.get("client_latency") != client_latency(streams):
        raise ValueError("inconsistent service latency percentiles")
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


def client_latency(streams):
    latency = {}
    for key in ("ttft_ms", "duration_ms", "tpot_ms"):
        values = sorted(sample[key] for sample in streams)
        latency[key] = {f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)}
    return latency


def worker_ticks(pid, workers, proc=Path("/proc"), *, sample_scheduler=False):
    """Read Linux task counters after a drained round, bracketing optional scheduler reads."""
    result = []
    for thread in (proc / str(pid) / "task").iterdir():
        try:
            stat = (thread / "stat").read_text()
        except (ProcessLookupError, FileNotFoundError):
            continue
        # The parenthesized comm can itself contain spaces or parentheses.
        head, sep, tail = stat.rpartition(") ")
        tid, _, name = head.partition(" (")
        if not name.startswith("quantinfer-cpu-"):
            continue
        # tail[0] is field 3 (state). utime, stime and starttime are 14, 15, 22.
        fields = tail.split()
        if not sep or tid != thread.name or len(fields) < 20:
            raise ValueError("invalid CPU worker stat")
        user, system, start = (int(fields[i]) for i in (11, 12, 19))
        if min(user, system, start) < 0:
            raise ValueError("invalid CPU worker ticks")
        row = dict(tid=int(tid), start_ticks=start, cpu_ticks=user + system)
        if sample_scheduler:
            # Field 39 records the processor on which the task last executed.
            if len(fields) < 37:
                raise ValueError("missing last processor in CPU worker stat")
            row["last_cpu"] = int(fields[36])
            row["read_begin_ns"] = time.monotonic_ns()
            try:
                sched = (thread / "schedstat").read_text().split()
            except FileNotFoundError:
                # CONFIG_SCHEDSTATS can be disabled. Keep the tick measurement.
                row["runtime_ns"] = None
            else:
                if len(sched) != 3 or not all(v.isdecimal() for v in sched):
                    raise ValueError("invalid CPU worker schedstat")
                row["runtime_ns"] = int(sched[0])
            row["read_end_ns"] = time.monotonic_ns()
        result.append(row)
    if len(result) != workers:
        raise ValueError(f"expected CPU time from {workers} workers, found {len(result)}")
    return sorted(result, key=lambda v: v["tid"])


def worker_schedule(before, after, cpus):
    """Estimate pool concurrency from independently bracketed per-thread counters."""
    readings = before + after
    if (len(cpus) != len(before) or len(set(cpus)) != len(cpus)
            or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
            or any(type(v.get("last_cpu")) is not int or v["last_cpu"] not in cpus for v in readings)):
        raise ValueError("worker sampled outside service CPUs")
    if (any(type(v.get(k)) is not int or v[k] < 0 for v in readings
            for k in ("read_begin_ns", "read_end_ns"))
            or any(v["read_end_ns"] < v["read_begin_ns"] for v in readings)
            or max(v["read_end_ns"] for v in before) >= min(v["read_begin_ns"] for v in after)):
        raise ValueError("invalid worker scheduler measurement window")
    # Enclose every read. The per-worker intervals can be slightly shorter.
    span = max(v["read_end_ns"] for v in after) - min(v["read_begin_ns"] for v in before)
    if (all("runtime_ns" in v and v["runtime_ns"] is None for v in readings)
            or all(type(v.get("runtime_ns")) is int and v["runtime_ns"] == 0 for v in readings)):
        return dict(window_ns=span, runtime_ns=None, average_running_workers=None)
    if (any(type(v.get("runtime_ns")) is not int or v["runtime_ns"] < 0 for v in readings)
            or any(b["runtime_ns"] <= a["runtime_ns"] for a, b in zip(before, after))):
        raise ValueError("incomplete or non-increasing CPU worker schedstat")
    durations = [b["runtime_ns"] - a["runtime_ns"] for a, b in zip(before, after)]
    if max(durations) > span:
        raise ValueError("CPU worker runtime exceeds measurement window")
    runtime = sum(durations)
    return dict(window_ns=span, runtime_ns=runtime, average_running_workers=runtime / span)


def worker_activity(before, after, tids, rounds, hz, *, cpus=None):
    """Exclude the first round, which can create the inference pool lazily."""
    ordered = sorted(tids)
    if (type(hz) is not int or hz <= 0 or type(rounds) is not int or rounds < 2
            or not tids or len(set(tids)) != len(tids)
            or any([v["tid"] for v in sample] != ordered for sample in (before, after))):
        raise ValueError("incomplete worker CPU evidence")
    elapsed = []
    for a, b in zip(before, after):
        if (any(type(v[k]) is not int or v[k] < 0
                for v in (a, b) for k in ("start_ticks", "cpu_ticks"))
                or a["start_ticks"] != b["start_ticks"]
                or b["cpu_ticks"] <= a["cpu_ticks"]):
            raise ValueError("replaced or inactive CPU worker")
        elapsed.append((b["cpu_ticks"] - a["cpu_ticks"]) / hz)
    schedule = {}
    if cpus is not None:
        schedule["scheduling"] = worker_schedule(before, after, cpus)
    return dict(**schedule, after_first_round=before, after_last_round=after, ticks_per_second=hz,
                seconds_by_tid=[dict(tid=t, seconds=s) for t, s in zip(ordered, elapsed)],
                seconds_per_delivered_token=sum(elapsed) / (TOKENS_PER_ROUND * (rounds - 1)))


def worker_cost(row):
    numa = row["numa"]
    stats = numa.get("worker_activity")
    tids = numa.get("loaded", {}).get("cpu_pool_tids", [])
    if not stats or len(tids) != numa["service_threads"]:
        raise ValueError("missing worker CPU evidence")
    before, after = stats["after_first_round"], stats["after_last_round"]
    # Older tick-only reports remain replayable. A partial scheduler trace
    # must not silently turn into a tick-only report.
    sampled = "scheduling" in stats or any(
        v.keys() & {"last_cpu", "runtime_ns", "read_begin_ns", "read_end_ns"} for v in before + after)
    actual = worker_activity(before, after, tids, row["rounds"], stats["ticks_per_second"],
                             cpus=numa["allowed_cpus"] if sampled else None)
    if stats != actual:
        raise ValueError("inconsistent worker CPU evidence")
    return actual["seconds_per_delivered_token"]


def run_replicas(plan, sample_dir, run):
    barrier = threading.Barrier(len(plan), timeout=90)

    def worker(node, cpus):
        try:
            root = sample_dir / f"node-{node}"
            root.mkdir()
            return run(root, (node, cpus, barrier))
        except BaseException:
            barrier.abort()
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(plan)) as pool:
        tasks = {node: pool.submit(worker, node, cpus) for node, cpus in plan.items()}
        results = {node: task.result() for node, task in tasks.items()}
    return {"replicas": results, **replica_window(results)}


def replica_seconds(row):
    start, end = (row["numa"][key] for key in ("start_monotonic", "end_monotonic"))
    if not math.isfinite(start) or not math.isfinite(end) or end <= start or end - start != row["seconds"]:
        raise ValueError("invalid NUMA measurement window")
    return end - start


def replica_window(results):
    """The common active interval and aggregate delivery over the full union."""
    for row in results.values():
        replica_seconds(row)
    starts = [row["numa"]["start_monotonic"] for row in results.values()]
    ends = [row["numa"]["end_monotonic"] for row in results.values()]
    overlap = min(ends) - max(starts)
    if overlap <= 0:
        raise ValueError("replica measurements did not overlap")
    tokens = sum(delivered_tokens(row) for row in results.values())
    return {"overlap_seconds": overlap,
            "aggregate_delivered_tokens_per_second": tokens / (max(ends) - min(starts))}


def paired_latency(solo, both):
    """Match the same two completed streams per deterministic round."""
    count = 2 * min(solo["rounds"], both["rounds"])
    streams = [row["complete_streams"] for row in (solo, both)]
    if count <= 0 or any(len(values) != 2 * row["rounds"]
                         for values, row in zip(streams, (solo, both))):
        raise ValueError("incomplete NUMA stream measurements")
    if any(a["case"] != b["case"] for a, b in zip(streams[0][:count], streams[1][:count])):
        raise ValueError("NUMA stream cases changed between phases")
    ratios = {}
    for metric in ("ttft_ms", "tpot_ms", "duration_ms"):
        times = []
        for values in streams:
            if any(not math.isfinite(v[metric]) or v[metric] <= 0 for v in values):
                raise ValueError("invalid NUMA client latency")
            times.append(sorted(v[metric] for v in values[:count]))
        for p in (95, 99):
            index = math.ceil(count * p / 100) - 1
            ratios[f"{metric}_p{p}"] = times[1][index] / times[0][index]
    return ratios


def imc_rates(numa, seconds):
    measurement = numa.get("imc")
    if measurement is None:
        return None, {}
    # Include the actual socket, representative and event encoding. Counts
    # and elapsed times are deliberately excluded from the identity.
    keys = ("socket", "cpu", "pmu", "type", "direction", "config")
    if (not isinstance(measurement, dict) or not isinstance(measurement.get("events"), list)
            or measurement.get("scope") != "physical socket, all processes"
            or measurement.get("bytes_per_cas") != 64):
        raise ValueError("missing or invalid NUMA bandwidth events")
    from numa_imc import event_rates
    rates = event_rates(measurement["events"], seconds)
    events = sorted(tuple(event[k] for k in keys) for event in measurement["events"])
    if rates != measurement.get("gb_per_second"):
        raise ValueError("stored IMC rates disagree with counter deltas")
    return events, rates


def scaling_ratios(isolated, concurrent):
    """Compare each concurrent process to a run with its peer processes absent."""
    replicas = concurrent["replicas"]
    if len(isolated) < 2 or isolated.keys() != replicas.keys():
        raise ValueError("matching isolated and concurrent replicas required")

    for key, value in replica_window(replicas).items():
        if concurrent.get(key) != value:
            raise ValueError("NUMA aggregate disagrees with replica measurement windows")

    def ratio(value, reference):
        if not all(math.isfinite(v) and v > 0 for v in (value, reference)):
            raise ValueError("positive finite replica measurements required")
        return value / reference

    def rate(row):
        return ratio(delivered_tokens(row), replica_seconds(row))

    per_node = {}
    sockets = set()
    inventory = None
    occupied = set()
    for node, solo in isolated.items():
        both = replicas[node]
        if str(solo["numa"]["node"]) != str(node):
            raise ValueError("NUMA placement disagrees with replica key")
        for key in ("node", "allowed_cpus", "client_cpu", "service_threads"):
            if solo["numa"][key] != both["numa"][key]:
                raise ValueError(f"replica placement changed on node {node}")
        placement = solo["numa"]
        cpus = placement["allowed_cpus"]
        assigned = {*cpus, placement["client_cpu"]}
        if (not cpus or len(cpus) != placement["service_threads"] or len(assigned) != len(cpus) + 1
                or any(type(cpu) is not int or cpu < 0 for cpu in assigned) or assigned & occupied):
            raise ValueError("expected separate service and driver CPUs on every NUMA node")
        occupied.update(assigned)
        if (solo["kv_page_tokens"], solo["concurrency"]) != (both["kv_page_tokens"], both["concurrency"]):
            raise ValueError(f"service settings changed on node {node}")
        metrics = {"delivered_tokens_per_second": ratio(rate(both), rate(solo))}
        if solo["numa"]["service_threads"] > 1:
            metrics["worker_cpu_seconds_per_token"] = ratio(worker_cost(both), worker_cost(solo))
            activity = [r["numa"]["worker_activity"].get("scheduling", {}) for r in (solo, both)]
            avg = [a.get("average_running_workers") for a in activity]
            if bool(activity[0]) != bool(activity[1]) or (avg[0] is None) != (avg[1] is None):
                raise ValueError("worker scheduler coverage changed between phases")
            if avg[0] is not None:
                metrics["average_running_workers"] = ratio(avg[1], avg[0])
        metrics.update(paired_latency(solo, both))
        first, baseline = imc_rates(solo["numa"], solo["seconds"])
        second, measured = imc_rates(both["numa"], both["seconds"])
        if first != second:
            raise ValueError(f"IMC events changed on node {node}")
        if first:
            socket = first[0][0]
            if socket in sockets:
                raise ValueError("IMC events on different replicas must cover distinct sockets")
            sockets.add(socket)
            # Discovery uses the same sysfs PMUs on every socket. A dropped
            # channel on both sides of a pair must not silently lower rates.
            channels = sorted(event[2:] for event in first)
            if inventory is None:
                inventory = channels
            elif inventory != channels:
                raise ValueError("inconsistent IMC channel inventory across replicas")
            for direction in ("read", "write"):
                metrics[f"imc_{direction}_gb_per_second"] = ratio(
                    measured[direction], baseline[direction])
        per_node[node] = metrics
    if sockets and len(sockets) != len(isolated):
        raise ValueError("incomplete IMC events across replicas")
    return {
        "aggregate_efficiency": ratio(concurrent["aggregate_delivered_tokens_per_second"],
                                      sum(rate(row) for row in isolated.values())),
        "overlap_fraction": ratio(concurrent["overlap_seconds"],
                                  max(row["seconds"] for row in replicas.values())),
        "per_node": per_node,
    }


def run_scaling(plan, sample_dir, run, pairs):
    """Alternate the phase order, keeping the same CPU and client masks in each phase."""
    if pairs < 1 or len(plan) < 2:
        raise ValueError("NUMA scaling requires a pair and at least two nodes")
    samples = []
    for index in range(pairs):
        root = sample_dir / f"pair-{index}"
        order = ["isolated", "concurrent"]
        if index % 2:
            order.reverse()
        for phase in order:
            folder = root / phase
            folder.mkdir(parents=True)
            if phase == "isolated":
                isolated = {}
                for node, cpus in plan.items():
                    single = run_replicas({node: cpus}, folder, run)
                    isolated[node] = single["replicas"][node]
            else:
                concurrent = run_replicas(plan, folder, run)
        samples.append({"order": order, "isolated": isolated, "concurrent": concurrent,
                        **pair_metrics(isolated, concurrent)})
    return {"samples": samples, "median_ratios": median_ratios(samples)}


def pair_metrics(isolated, concurrent):
    ratios = scaling_ratios(isolated, concurrent)
    streams = {node: 2 * min(solo["rounds"], concurrent["replicas"][node]["rounds"])
               for node, solo in isolated.items()}
    return {"paired_streams": streams, "ratios": ratios}


def median_ratios(samples):
    ratios = [sample["ratios"] for sample in samples]
    plan = ratios[0]["per_node"]
    summary = {key: statistics.median(row[key] for row in ratios)
               for key in ("aggregate_efficiency", "overlap_fraction")}
    summary["per_node"] = {
        node: {key: statistics.median(row["per_node"][node][key] for row in ratios)
               for key in ratios[0]["per_node"][node]} for node in plan
    }
    return summary


def _index_map(mapping, name):
    """Accept native integer keys or the corresponding canonical JSON keys."""
    if not isinstance(mapping, dict):
        raise ValueError(f"missing NUMA {name}")
    result = {}
    for key, value in mapping.items():
        if isinstance(key, str) and key.isdecimal() and str(int(key)) == key:
            key = int(key)
        if type(key) is not int or key < 0 or key in result:
            raise ValueError(f"invalid NUMA {name} index")
        result[key] = value
    return result


def verify_placement(placement):
    """Recheck each endpoint against its own replica, without consulting the replay host."""
    node, cpus = placement["node"], set(placement["allowed_cpus"])
    if type(node) is not int or node < 0:
        raise ValueError("invalid NUMA node")

    def indices(ids):
        return (isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)
                and ids == sorted(set(ids)))

    leader = None
    for phase in ("startup", "loaded"):
        snapshot = placement.get(phase)
        if not isinstance(snapshot, dict):
            raise ValueError(f"missing NUMA {phase} snapshot")
        masks = _index_map(snapshot.get("thread_affinity"), "thread affinity")
        allowed = _index_map(snapshot.get("thread_mems_allowed"), "memory permissions")
        if (len(masks) < 2 or 0 in masks or masks.keys() != allowed.keys()
                or any(not indices(v) or not v or not set(v) <= cpus for v in masks.values())
                or any(not indices(v) or node not in v for v in allowed.values())):
            raise ValueError(f"invalid NUMA {phase} thread placement")
        # Older snapshots list all TIDs but do not identify the process leader.
        pid = snapshot.get("pid")
        if pid is not None and (type(pid) is not int or pid not in masks):
            raise ValueError("missing NUMA service leader")
        if phase == "startup":
            leader = pid
        elif pid != leader:
            raise ValueError("NUMA service leader changed during measurement")

        memory = {}
        for kind in ("mapped", "anonymous"):
            values = _index_map(snapshot.get(f"{kind}_kib_by_node"), kind)
            if any(type(v) is not int or v < 0 for v in values.values()) or not values.get(node):
                raise ValueError(f"invalid NUMA {kind} memory")
            fraction = snapshot.get(f"local_{kind}_fraction")
            if type(fraction) is not float or fraction != values[node] / sum(values.values()):
                raise ValueError(f"inconsistent NUMA {kind} locality")
            memory[kind] = values
        if any(kib > memory["mapped"].get(n, 0) for n, kib in memory["anonymous"].items()):
            raise ValueError("NUMA anonymous memory exceeds mapped memory")

        if phase == "loaded":
            tids = snapshot.get("cpu_pool_tids")
            assignments = _index_map(snapshot.get("possible_cpu_by_worker"), "worker assignment")
            workers = placement["service_threads"]
            if (not indices(tids) or len(tids) != (workers if workers > 1 else 0)
                    or set(tids) != assignments.keys() or not set(tids) <= masks.keys()
                    or leader in tids
                    or any(type(cpu) is not int or cpu not in masks[t] for t, cpu in assignments.items())
                    or len(set(assignments.values())) != len(tids)):
                raise ValueError("invalid NUMA worker assignment")


def validate_topology(topology, node, assigned, events):
    """A PMU may sit on a worker's sibling, but a client or another worker cannot."""
    records = _index_map(topology, "CPU topology")
    representatives = {cpu for _, cpu, *_ in events or ()}
    if set(records) != assigned | representatives:
        raise ValueError("incomplete NUMA CPU topology")
    cores = {}
    for cpu, record in records.items():
        if not isinstance(record, dict) or type(record.get("node")) is not int or record["node"] != node:
            raise ValueError("CPU topology disagrees with NUMA node")
        socket, siblings = record.get("socket"), record.get("siblings")
        if (type(socket) is not int or socket < 0 or not isinstance(siblings, list)
                or any(type(s) is not int or s < 0 for s in siblings)
                or cpu not in siblings or siblings != sorted(set(siblings))):
            raise ValueError("invalid physical CPU topology")
        if events and socket != events[0][0]:
            raise ValueError("IMC socket differs from CPU topology")
        if len(assigned.intersection(siblings)) > 1:
            raise ValueError("service or client CPUs share a physical core")
        for sibling in siblings:
            if cores.setdefault(sibling, record) != record:
                raise ValueError("inconsistent CPU sibling topology")
    return set(cores)


def verify_scaling(report, pairs, *, require_imc=False, require_topology=False,
                   duration_seconds=1, minimum_rounds=10, nodes=None, threads=None, kv_page_tokens=None):
    """Replay the recorded pairs, optionally pinning the requested replica configuration."""
    samples = report["samples"]
    if type(pairs) is not int or pairs < 1 or len(samples) != pairs:
        raise ValueError("incomplete NUMA scaling pairs")

    # The collector selects one thread count and one KV layout for every
    # node. Checking each replica only against itself misses mixed settings
    # and consistently replaying a different workload.
    first = _index_map(samples[0]["isolated"], "replica")
    if len(first) < 2:
        raise ValueError("expected multiple NUMA nodes")
    if nodes is not None and (len(nodes) != len(first) or any(type(n) is not int for n in nodes)
                              or set(nodes) != first.keys()):
        raise ValueError("NUMA nodes differ from requested nodes")
    initial = next(iter(first.values()))
    if threads is None:
        threads = initial["numa"]["service_threads"]
    if kv_page_tokens is None:
        kv_page_tokens = initial["kv_page_tokens"]
    if type(threads) is not int or threads <= 0 or type(kv_page_tokens) is not int or kv_page_tokens not in PAGE_SIZES:
        raise ValueError("invalid NUMA service settings")

    # Legacy reports had no physical CPU inventory. Never mix them with
    # snapshots that have topology or use them for a new hardware run.
    check_topology = require_topology or any(
        "cpu_topology" in row["numa"] for row in samples[0]["isolated"].values())

    def settings(row, occupied=None):
        placement = row["numa"]
        if (type(placement["service_threads"]) is not int or placement["service_threads"] != threads
                or row["kv_page_tokens"] != kv_page_tokens):
            raise ValueError("NUMA replica differs from requested service settings")
        events, _ = imc_rates(placement, row["seconds"])
        if require_imc and not events:
            raise ValueError("missing requested IMC measurements")
        if occupied is not None and check_topology:
            assigned = {*placement["allowed_cpus"], placement["client_cpu"]}
            siblings = validate_topology(placement.get("cpu_topology"), placement["node"], assigned, events)
            if occupied & siblings:
                raise ValueError("NUMA replicas share physical cores")
            occupied.update(siblings)
        schedule = placement.get("worker_activity", {}).get("scheduling", {})
        return (placement["allowed_cpus"], placement["client_cpu"], placement["service_threads"],
                placement.get("cpu_topology"),
                row["kv_page_tokens"], row["concurrency"], events,
                bool(schedule), schedule.get("runtime_ns") is not None)

    reference = {node: settings(row) for node, row in samples[0]["isolated"].items()}
    previous_end = -math.inf
    for index, sample in enumerate(samples):
        order = ["isolated", "concurrent"]
        if index % 2:
            order.reverse()
        isolated = sample["isolated"]
        if sample["order"] != order or isolated.keys() != reference.keys():
            raise ValueError("NUMA measurement order or node set changed")
        for runs in (isolated, sample["concurrent"]["replicas"]):
            occupied = set()
            for node, row in runs.items():
                # Recheck every raw round, even on the longer side of a
                # matched latency sample. Replay must enforce the same
                # service checks as the live collector.
                validate_soak(row, duration_seconds=duration_seconds, minimum_rounds=minimum_rounds)
                verify_placement(row["numa"])
                if node not in reference or settings(row, occupied) != reference[node]:
                    raise ValueError("NUMA settings changed between pairs or phases")
        for key, value in pair_metrics(isolated, sample["concurrent"]).items():
            if sample.get(key) != value:
                raise ValueError(f"inconsistent NUMA {key}")

        for node, solo in isolated.items():
            both = sample["concurrent"]["replicas"][node]
            count = min(solo["rounds"], both["rounds"])
            for row in (solo, both):
                check_soak_prefix(row, count)

        # All replicas share a monotonic clock on this host. JSON object
        # order need not match the order in which solo replicas were run.
        for phase in order:
            runs = isolated if phase == "isolated" else sample["concurrent"]["replicas"]
            windows = sorted((row["numa"]["start_monotonic"], row["numa"]["end_monotonic"])
                             for row in runs.values())
            if phase == "concurrent":
                windows = [(windows[0][0], max(end for _, end in windows))]
            for start, end in windows:
                if start < previous_end:
                    raise ValueError("NUMA phases overlap or contradict the recorded order")
                previous_end = end
    if report.get("median_ratios") != median_ratios(samples):
        raise ValueError("inconsistent NUMA median ratios")
