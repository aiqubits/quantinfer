"""Measure concurrent service replicas on distinct, locally available Linux NUMA nodes."""
import concurrent.futures
import os
from pathlib import Path
import threading


def placements(nodes, root=Path("/sys/devices/system/node"), allowed=None):
    if len(nodes) < 2 or len(set(nodes)) != len(nodes) or min(nodes) < 0:
        raise ValueError("select at least two distinct NUMA nodes")
    allowed = os.sched_getaffinity(0) if allowed is None else allowed
    result = {}
    used = set()
    for node in nodes:
        path = root / f"node{node}"
        cpus = {cpu for cpu in allowed if (path / f"cpu{cpu}").exists()}
        if not cpus or cpus & used:
            raise ValueError(f"NUMA node {node} has no independent CPUs in the allowed mask")
        used.update(cpus)
        result[node] = cpus
    return result


def resident_kib(numa_maps):
    # Include file-backed mappings. Shared pages can appear in several
    # replicas, so never sum these per-process observations into host RSS.
    totals = {}
    for line in numa_maps.splitlines():
        fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
        for key, count in fields.items():
            if key.startswith("N") and key[1:].isdigit():
                size = int(fields.get("kernelpagesize_kB", 0))
                if size <= 0 or int(count) < 0:
                    raise ValueError("invalid NUMA page accounting")
                totals[int(key[1:])] = totals.get(int(key[1:]), 0) + int(count) * size
    if not sum(totals.values()):
        raise ValueError("no resident page information")
    return totals


def snapshot(pid, node, cpus, proc=Path("/proc"), affinity=None):
    task = proc / str(pid)
    affinity = os.sched_getaffinity if affinity is None else affinity
    masks = {}
    for thread in (task / "task").iterdir():
        tid = int(thread.name)
        try:
            mask = affinity(tid)
        except ProcessLookupError:
            # A short-lived request task may have exited since enumeration.
            continue
        if not mask or not mask <= cpus:
            raise ValueError(f"thread {tid} escaped node {node} with CPUs {sorted(mask)}")
        masks[tid] = sorted(mask)
    if pid not in masks or len(masks) < 2:
        raise ValueError("service leader and worker affinity required")
    memory = resident_kib((task / "numa_maps").read_text())
    if not memory.get(node):
        raise ValueError(f"no resident memory on selected node {node}")
    return {"thread_affinity": masks, "mapped_kib_by_node": memory,
            "local_mapped_fraction": memory[node] / sum(memory.values())}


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
    starts = [row["numa"]["start_monotonic"] for row in results.values()]
    ends = [row["numa"]["end_monotonic"] for row in results.values()]
    overlap = min(ends) - max(starts)
    if overlap <= 0:
        raise ValueError("replica measurements did not overlap")
    # Each round yields three complete 8-token responses and one first token.
    tokens = sum(25 * row["rounds"] for row in results.values())
    return {"replicas": results, "overlap_seconds": overlap,
            "aggregate_delivered_tokens_per_second": tokens / (max(ends) - min(starts))}
