"""Optional socket-wide DRAM observations for Linux x86-64 service replicas."""
import ctypes
import math
import os
from pathlib import Path
import platform
import re
import struct


def _indices(spec):
    for field in spec.split(","):
        first, dash, last = field.strip().partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise ValueError(f"invalid sysfs range {field}")
        lo, hi = int(first), int(last or first)
        if hi < lo:
            raise ValueError(f"descending sysfs range {field}")
        yield from range(lo, hi + 1)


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
        for bit in _indices(bits):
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
        representatives = list(_indices((pmu / "cpumask").read_text()))
        for socket, node in sockets.items():
            candidates = [cpu for cpu in representatives if package(cpu) == socket]
            if len(candidates) != 1 or candidates[0] not in plan[node]:
                raise ValueError(f"{pmu.name} requires one allowed representative on socket {socket}")
            for direction in ("read", "write"):
                events[node].append(dict(socket=socket, cpu=candidates[0], pmu=pmu.name, type=kind,
                                         direction=direction, config=_event(pmu, direction)))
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


def bandwidth(before, after, seconds):
    rates = {"read": 0., "write": 0.}
    rows = []
    for (event, start), (other, end) in zip(before, after, strict=True):
        count, enabled, running = (b - a for a, b in zip(start, end, strict=True))
        if event != other or count < 0 or enabled <= 0 or running != enabled:
            raise ValueError("IMC counter changed, reset, unavailable or multiplexed")
        if not math.isfinite(seconds) or seconds <= 0 or abs(enabled / 1e9 / seconds - 1) > .01:
            raise ValueError("IMC interval differs from the service measurement")
        rate = count * 64 / enabled  # bytes/ns = decimal GB/s
        rates[event["direction"]] += rate
        rows.append({**event, "cas": count, "enabled_ns": enabled, "running_ns": running})
    if not all(rates.values()):
        raise ValueError("missing read or write traffic")
    return {"scope": "physical socket, all processes", "bytes_per_cas": 64,
            "gb_per_second": rates, "events": rows}
