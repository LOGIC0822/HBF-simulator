"""Run a trace-verified GEMM plan on the shared GPU, L2 and Hybrid resources.

From the repository root run python3 -B -m v5ir.runtime --help.
The temporary worker format contains one event graph and byte offsets per
output tile. All run-time decisions (including Split-K waits) belong to C++.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

from .checker import Buffer
from .compact import TileGraph
from .ir import require
from .tiles import coordinate
from .hardware import DEFAULT, hardware as memory_profile, legacy_pool

# Single-kernel diagnostics and online sessions share the same physical defaults.
HARDWARE = PROFILE = DEFAULT
_GPU = memory_profile()["gpu"]


def align(x, unit):
    return (x + unit - 1) // unit * unit


@dataclass(frozen=True)
class GPU:
    # Scheduling and service hypotheses, separate from the trace and v4 ports.
    sms: int = _GPU["sms"]
    clock_hz: int = _GPU["clock_hz"]
    tensor_flops: int = _GPU["tensor_flops"]
    scalar_ops: int = _GPU["scalar_ops"]
    stream_credits: int = _GPU["stream_credits"]
    sm_credits: int = _GPU["sm_credits"]
    gap_cycles: int = _GPU["gap_cycles"]
    packet_bytes: int = _GPU["packet_bytes"]
    peer_cycles: int = _GPU["peer_cycles"]
    regs: int = _GPU["regs"]
    shared_B: int = _GPU["shared_B"]
    warps: int = _GPU["warps"]
    blocks: int = _GPU["blocks"]

    def residency(self, resources):
        block = resources["block"]
        require(len(block)==3 and min(block)>0,"invalid thread block")
        threads = math.prod(block)
        nw = threads // 32
        registers = resources["registers"]
        smem = resources["smem"]
        require(threads == 32*nw and 0<nw<=32 and registers > 0 and smem >= 0,
                "missing CTA resource evidence")
        regs = nw * align(registers*32, 256)
        slots = min(self.blocks, self.warps//nw, self.regs//regs)
        if smem:
            slots = min(slots, self.shared_B//align(smem, 128))
        require(slots > 0, "CTA cannot reside on one SM")
        return slots


def compile_plan(plan, route, tiles):
    require(route in ("local", "direct", "staged"), "unknown weight route")
    m, n, k = plan["shape"]
    require(route=="local" or 2*n*k % 4096 == 0, "unaligned HBF weight extent")
    a = align(2*n*k, 4096)
    buffers = dict(A=Buffer(a, m*k, allocation="A"),
                   B=Buffer(0, n*k, placement=route, allocation="B"),
                   C=Buffer(align(a+2*m*k, 4096), m*n, allocation="C"))
    return bind_gemm(plan, buffers, tiles)


def bind_gemm(plan, buffers, tiles=0):
    """Keep the compact translation proof for GEMMs in a larger address space."""
    launch = dict(kernel=plan["kernel"]["name"], **plan["kernel"]["resources"])
    m, n, k = plan["shape"]
    graph = TileGraph(plan, launch, buffers)
    events = graph.events(graph.rebind(launch, buffers), (0, 0))
    total = graph.gx*graph.gy
    require(0 <= tiles <= total, "tile prefix outside grid")
    shifts = []
    for tile in range(tiles or total):
        i, j = coordinate(graph.order, tile%graph.gx, tile//graph.gx, graph.gx, graph.gy)
        shifts.append((2*i*graph.bm*k, 2*j*graph.bn*k, 2*(i*graph.bm*n+j*graph.bn)))
    require(shifts[0] == (0, 0, 0) and len(set(shifts)) == len(shifts), "invalid tile translation")
    return graph, buffers, events, shifts


def runs(e):
    if not e.tensor:
        return
    pattern = e.offsets.pattern
    width = pattern.columns*e.width
    for first, count, stride in pattern.runs:
        base = e.buffer.base + (first+e.offsets.shift)*e.width
        step = stride*e.width
        if count > 1 and step >= width:
            yield base, width, count, step
        else:
            # Keep the observed order, even for decreasing or repeated rows.
            for i in range(count):
                yield base+i*step, width, 1, 0


def write_hardware(file, hardware, gpu, slots, capacity, repeats, logged):
    l2, hbm, hybrid = (hardware[k] for k in ("l2", "hbm", "hybrid"))
    require((l2["partitions"], l2["ways"], l2["slices"], l2["placement"], l2["replacement"],
             l2["return_organization"]) == (2, 16, 80, "xor", "LRU", "per-slice") and
            l2["sum_slice_GBs"] == 80*l2["slice_GBs"] and hbm["backend"] == "fast_grouped"
            and hybrid["immutable_page_B"] == 4096, "unsupported hardware profile")
    require(0 <= capacity and capacity % 4096 == 0 and logged >= 0 and repeats > 0
            and math.isfinite(hbm["bandwidth_GBs"]) and hbm["bandwidth_GBs"] > 0
            and min(asdict(gpu).values()) > 0, "invalid resource or repeat count")
    def line(*items):
        print(*items, file=file)

    mapping = hbm.get("mapping", "linear")
    fill_bytes = l2.get("fill_bytes_per_slice", 0)
    require(mapping in ("linear","xor") and 0 < hbm["groups"] <= 40 and
            (mapping == "linear" or (hbm["groups"] & (hbm["groups"]-1)) == 0), "invalid group mapping")
    require(isinstance(fill_bytes,int) and (not fill_bytes or fill_bytes >= 256 and fill_bytes % 32 == 0),
            "a slice must fit a complete 256 B pair")
    line(gpu.sms, gpu.clock_hz, slots, gpu.tensor_flops, gpu.scalar_ops, gpu.stream_credits,
         gpu.sm_credits, gpu.gap_cycles, gpu.packet_bytes, gpu.peer_cycles)
    line(l2["capacity_B"], l2["lookup_ns"], l2["sum_slice_GBs"], l2["fill_slots_per_slice"],
         l2["readers_per_fill"], l2["descriptors_per_slice"])
    line(hbm["bandwidth_GBs"], hbm["propagation_ns"], 0)
    line(hbm["groups"], hbm["stripe_B"], hbm["quantum_B"], hbm["queue_entries_per_direction"],
         hbm["read_to_write_ns"], hbm["write_to_read_ns"], mapping, fill_bytes)
    for p in (hardware["gpu_return"], hybrid["hbf_return"], hybrid["rx"], hybrid["lhb"]):
        line(p["gbps"], p["latency_ns"], p.get("max_in_flight", 0))
    line(hybrid["device_credits"], hybrid["rx_capacity_B"], hybrid["gpu_receiver_capacity_B"],
         hybrid["l2_fill_capacity_B"], capacity)


def write_tiles(file, events, shifts, depth):
    def line(*items):
        print(*items, file=file)
    line(len(shifts), depth, len(events))
    for row in shifts:
        line(*row)
    for index, e in enumerate(events):
        rows = list(runs(e))
        require(e.id == index and sum(width*count for _,width,count,_ in rows) == e.nbytes,
                "event conversion mismatch")
        line(e.iteration[0] if depth>1 else 0, e.kind, e.tensor or "-",
             e.buffer.version if e.tensor else 0, e.work, len(e.deps), len(rows), *sorted(e.deps))
        for row in rows:
            line(*row)


def export(file, compiled, hardware, gpu, route, capacity, repeats, logged):
    graph, buffers, events, shifts = compiled
    resources = graph.plan["kernel"]["resources"]
    depth = resources["grid"][2]
    slots = gpu.residency(resources)

    def line(*items):
        print(*items, file=file)

    line("v5-worker-2", route, repeats, logged)
    for buf in buffers.values():
        line(buf.base, 2*buf.count)
    write_hardware(file, hardware, gpu, slots, capacity, repeats, logged)
    write_tiles(file, events, shifts, depth)
    return slots


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(plan, worker, out, *, route="local", tiles=0, repeats=1, logged=1, capacity=None,
        gpu=GPU(), hbm_gbps=None, device_credits=None, link_gbps=None, rx_bytes=None):
    worker, plan = worker.resolve(strict=True), plan.resolve(strict=True)
    hardware = memory_profile()
    if capacity is None:
        capacity = legacy_pool(hardware,route)
    if hbm_gbps is not None:
        hardware["hbm"]["bandwidth_GBs"] = hbm_gbps
    if device_credits is not None:
        require(route != "local" and device_credits > 0, "HBF credits require a remote route")
        hardware["hybrid"]["device_credits"] = device_credits
    if rx_bytes is not None:
        require(route == "staged" and rx_bytes > 0 and rx_bytes % 4096 == 0, "invalid staged RX capacity")
        hardware["hybrid"]["rx_capacity_B"] = rx_bytes
    if link_gbps is not None:
        require(route != "local" and math.isfinite(link_gbps) and link_gbps > 0,
                "HBF return rate requires a remote route")
        hardware["hybrid"]["hbf_return"]["gbps"] = link_gbps
    compiled = compile_plan(json.loads(plan.read_text()), route, tiles)
    graph, buffers, events, shifts = compiled
    out.mkdir(parents=True, exist_ok=False)
    with (out/"plan.txt").open("w") as file:
        slots = export(file, compiled, hardware, gpu, route, capacity, repeats, logged)
    manifest = dict(schema="v5-worker-2", profile_sha256=sha(PROFILE), plan=str(plan), plan_sha256=sha(plan),
                    worker=str(worker), worker_sha256=sha(worker), input_sha256=sha(out/"plan.txt"),
                    hardware_source_sha256=sha(HARDWARE), hardware=hardware, gpu=asdict(gpu),
                    route=route, capacity_B=capacity, repeats=repeats, logged=logged,
                    grid=graph.plan["kernel"]["resources"]["grid"], tiles=len(shifts),
                    allocations={t: asdict(b) for t,b in buffers.items()}, events_per_tile=len(events),
                    slots_per_sm=slots, cache_policy="write-allocate, write-through")
    def save():
        (out/"run.json").write_text(json.dumps(manifest, indent=2)+"\n")
    save()
    start = time.monotonic()
    with (out/"run.log").open("w") as log:
        subprocess.run([worker], cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest["worker_seconds"] = time.monotonic()-start
    save()
    with (out/"summary.csv").open() as f:
        data = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    require(len(data)==repeats, "incomplete summary")
    return data


def run_many(plans, worker, out, *, jobs=1, **options):
    """Replay independent plans in isolated workers. Each keeps its own repeat state."""
    require(jobs > 0 and plans, "need at least one worker and one plan")
    inputs = [plan.resolve(strict=True) for plan in plans]
    worker = worker.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=False)

    def execute(item):
        index, plan = item
        name = f"{index:03d}-{plan.stem}"
        rows = run(plan, worker, out/name, **options)
        return dict(plan=str(plan), directory=name, rows=rows)

    # Only the driver waits on threads. C++ workers run in separate processes,
    # with distinct SystemC sessions, simulation clocks and memory hierarchies.
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(len(inputs), jobs)) as pool:
        results = list(pool.map(execute, enumerate(inputs)))
    report = dict(jobs=min(len(inputs), jobs), wall_seconds=time.monotonic()-start, runs=results)
    (out/"batch.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, nargs="+", help="one plan or several independent plans")
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers across independent plans only")
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="fresh directory")
    parser.add_argument("--route", choices=("local","direct","staged"), default="local")
    parser.add_argument("--tiles", type=int, default=0, help="first N output tiles incl. all z, 0 = entire grid")
    parser.add_argument("--repeats", type=int, default=1, help="retain caches between launches")
    parser.add_argument("--logged", type=int, default=1, help="trace the first N output tiles")
    parser.add_argument("--capacity", type=int, help="LHB or HBM replica space in bytes")
    parser.add_argument("--hbm-gbps", type=float, help="HBM service in decimal GB/s")
    parser.add_argument("--device-credits", type=int, help="maximum outstanding SDK reads")
    parser.add_argument("--rx-bytes", type=int, help="staged RX capacity in whole pages, expressed in bytes")
    parser.add_argument("--link-gbps", type=float, help="return link after SDK in decimal GB/s")
    parser.add_argument("--sms", type=int, default=GPU.sms)
    parser.add_argument("--stream-credits", type=int, default=GPU.stream_credits)
    parser.add_argument("--tensor-flops", type=int, default=GPU.tensor_flops, help="per SM per cycle")
    args = vars(parser.parse_args())
    gpu = GPU(**{k:args.pop(k) for k in ("sms", "stream_credits", "tensor_flops")})
    plans = args.pop("plan")
    jobs = args.pop("jobs")
    if jobs < 1:
        parser.error("--jobs must be positive")
    if len(plans) == 1:
        result = run(plans[0], **args, gpu=gpu)
    else:
        result = run_many(plans, jobs=jobs, **args, gpu=gpu)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
