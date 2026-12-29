"""Optional socket-wide DRAM observations for Linux x86-64 service replicas."""
import ctypes
import math
import os
from pathlib import Path
import platform
import re
import struct

from numa_service import linux_indices


def _event(pmu, direction):
    path = pmu / "events" / f"cas_count_{direction}"
    # Intel IMC sysfs exposes the conversion from the raw counter to MiB.
    unit = path.with_suffix(".unit").read_text().strip()
    scale = float(path.with_suffix(".scale").read_text())
    if unit != "MiB" or scale * 2**20 != 64:
        raise ValueError(f"expected 64-byte CAS events on {pmu.name}")
    config = occupied = 0
    fields = set()
    for term in path.read_text().strip().split(","):
        name, value = term.split("=")
        if name not in ("event", "umask") or name in fields:
            raise ValueError(f"unsupported IMC event term {term}")
        fields.add(name)
        register, bits = (pmu / "format" / name).read_text().strip().split(":")
        number = int(value, 0)
        if register != "config" or number < 0:
            raise ValueError(f"unsupported event format for {name}")
        for bit in linux_indices(bits):
            if bit >= 64 or occupied & (1 << bit):
                raise ValueError("overlapping or invalid event fields")
            occupied |= 1 << bit
            config |= (number & 1) << bit
            number >>= 1
        if number:
            raise ValueError(f"out-of-range event term {term}")
    if "event" not in fields or not config:
        raise ValueError(f"missing event in {path}")
    return config


def _validate_inventory(events):
    """Each physical socket has one read/write pair per distinct Linux PMU."""
    channels, types = {}, {}
    socket_id = None
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("invalid IMC event")
        pmu = event.get("pmu")
        if not isinstance(pmu, str) or not re.fullmatch(r"uncore_imc_[0-9]+", pmu):
            raise ValueError("invalid IMC channel")
        for key, limit in (("socket", 2**31), ("cpu", 2**31), ("type", 2**32), ("config", 2**64)):
            n = event.get(key)
            if type(n) is not int or not 0 <= n < limit:
                raise ValueError(f"invalid IMC {key}")
        if not event["config"]:
            raise ValueError("missing IMC event encoding")
        if socket_id is None:
            socket_id = event["socket"]
        if event["socket"] != socket_id:
            raise ValueError("expected one socket per IMC inventory")
        # perf_event_open selects the PMU by type, not by sysfs directory.
        kind, cpu = event["type"], event["cpu"]
        if types.setdefault(kind, pmu) != pmu:
            raise ValueError("IMC channels share a PMU type")
        identity, directions = channels.setdefault(pmu, ((kind, cpu), {}))
        if identity != (kind, cpu):
            raise ValueError("mismatched IMC channel representatives")
        direction = event.get("direction")
        if direction not in ("read", "write") or direction in directions:
            raise ValueError("unexpected or duplicate IMC event")
        if event["config"] in directions.values():
            raise ValueError("identical IMC read and write encodings")
        directions[direction] = event["config"]
    if not channels or any(len(directions) != 2 for _, directions in channels.values()):
        raise ValueError("expected read/write events for every IMC channel")


def discover(plan, root=Path("/sys")):
    """Resolve PMU representatives by physical socket, never by node numbering."""
    pmus = sorted(p for p in (root / "bus/event_source/devices").glob("uncore_imc_*")
                  if re.fullmatch(r"uncore_imc_[0-9]+", p.name))
    if not pmus:
        raise ValueError("no Intel uncore_imc counters available")

    def package(cpu):
        path = root / f"devices/system/cpu/cpu{cpu}/topology/physical_package_id"
        return int(path.read_text())

    sockets = {}
    for node, cpus in plan.items():
        ids = {package(cpu) for cpu in cpus}
        if len(ids) != 1 or min(ids) < 0 or ids & sockets.keys():
            raise ValueError("IMC measurements require a distinct physical socket per replica")
        sockets[ids.pop()] = node
    events = {node: [] for node in plan}
    for pmu in pmus:
        kind = int((pmu / "type").read_text())
        representatives = list(linux_indices((pmu / "cpumask").read_text()))
        for socket, node in sockets.items():
            candidates = [cpu for cpu in representatives if package(cpu) == socket]
            if len(candidates) != 1 or candidates[0] not in plan[node]:
                raise ValueError(f"{pmu.name} requires one allowed representative on socket {socket}")
            for direction in ("read", "write"):
                events[node].append(dict(socket=socket, cpu=candidates[0], pmu=pmu.name, type=kind,
                                         direction=direction, config=_event(pmu, direction)))
    for inventory in events.values():
        _validate_inventory(inventory)
    return events


def _open(event):
    if platform.system() != "Linux" or platform.machine() != "x86_64" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise ValueError("IMC counters require Linux x86-64")
    # perf_event_attr v0. Request raw count, time enabled and time running.
    attr = ctypes.create_string_buffer(64)
    struct.pack_into("=IIQQQQ", attr, 0, event["type"], 64, event["config"], 0, 0, 3)
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    # Linux x86-64 perf_event_open. System-wide counting on the PMU's
    # representative CPU, no group, PERF_FLAG_FD_CLOEXEC.
    fd = syscall(298, attr, -1, event["cpu"], -1, 8)
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"{event['pmu']} on CPU {event['cpu']}: {os.strerror(error)}")
    return fd


def open_counters(events, stack):
    counters = []
    for event in events:
        fd = _open(event)
        stack.callback(os.close, fd)
        counters.append((event, fd))
    return counters


def snapshot(counters):
    return [(event, struct.unpack("=QQQ", os.read(fd, 24))) for event, fd in counters]


def event_rates(rows, seconds):
    """Recompute decimal GB/s from CAS deltas and non-multiplexed PMU windows."""
    rates = {"read": [], "write": []}
    rows = list(rows)
    _validate_inventory(rows)
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid IMC measurement interval")
    for row in rows:
        count, enabled, running = (row.get(k) for k in ("cas", "enabled_ns", "running_ns"))
        if (any(type(v) is not int for v in (count, enabled, running)) or count < 0
                or enabled <= 0 or running != enabled):
            raise ValueError("IMC counter reset, unavailable or multiplexed")
        if abs(enabled / 1e9 / seconds - 1) > .01:
            raise ValueError("IMC interval differs from the service measurement")
        rates[row["direction"]].append(count * 64 / enabled)  # bytes/ns = decimal GB/s
    totals = {direction: math.fsum(values) for direction, values in rates.items()}
    if not all(totals.values()):
        raise ValueError("missing read or write traffic")
    return totals


def bandwidth(before, after, seconds):
    rows = []
    for (event, start), (other, end) in zip(before, after, strict=True):
        if event != other:
            raise ValueError("IMC counter changed")
        count, enabled, running = (b - a for a, b in zip(start, end, strict=True))
        rows.append({**event, "cas": count, "enabled_ns": enabled, "running_ns": running})
    return {"scope": "physical socket, all processes", "bytes_per_cas": 64,
            "gb_per_second": event_rates(rows, seconds), "events": rows}
