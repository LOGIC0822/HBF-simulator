"""Estimate all-rank MoE deployment/SLA boundaries from timed SSN expert bursts."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from common import digest, read_csv, write_csv, write_json
from moe import MODELS, quantiles
from moe_model import BW_EFF, COMPUTE_EFF, DEGREES, Deployment, MODES, OPS, PEAK
from routes import CONTEXT, PROFILES, WARM, partition


def io_profiles(path):
    groups = {}
    for row in read_csv(path):
        key = row["model"], int(row["hbm_gbps"]), row["route"]
        groups.setdefault(key, []).append((int(row["experts"]), float(row["read_ms"]), float(row["busy_ms"])))
    result = {}
    for key, rows in groups.items():
        entries = np.array([(0, 0, 0), *sorted(rows)])
        assert np.all(np.diff(entries[:, 0]) > 0)
        largest = int(entries[-1, 0])
        count = np.arange(161)
        result[key] = [count // largest * entries[-1, i]
                       + np.interp(count % largest, entries[:, 0], entries[:, i]) for i in (1, 2)]
    return result


def cache_steps(cfg, counts, first):
    # Expert e resides on rank e % n. Recency is independent for every layer and rank.
    shape = (cfg.ml, cfg.local, cfg.n)
    stamps = np.full(shape, -1, dtype=np.int64)
    for step, (load, order) in enumerate(zip(counts, first)):
        load, order = load.reshape(shape), order.reshape(shape)
        selected = load > 0
        if cfg.slots == cfg.local:
            hits = selected
        elif cfg.slots:
            boundary = np.partition(stamps, cfg.local - cfg.slots, axis=1)[:, cfg.local - cfg.slots, :]
            hits = selected & (stamps >= boundary[:, None, :]) & (stamps >= 0)
        else:
            hits = np.zeros(shape, dtype=bool)
        stamps = np.where(selected, (step+1)*65536 + order, stamps)
        if step >= WARM:
            yield load.sum(axis=1), selected.sum(axis=1), hits.sum(axis=1)


def forward(cfg, base, step, supply, busy, route):
    assigned, selected, hits = step
    misses = selected - hits
    flops = assigned * float(cfg.exp)
    core_compute = flops / (PEAK * COMPUTE_EFF) * 1000
    # Device supply includes both staging writes and reads. Only experts already
    # resident in HBM add a weight-read in the GPU-side roofline.
    activation_bytes = assigned*(4*cfg.h + 4*cfg.exp//(6*cfg.h))
    local_bytes = hits*cfg.exp + activation_bytes
    remote_bytes = misses*cfg.exp
    read_ms = supply[misses]
    busy_ms = busy[misses]
    native_hbm = remote_bytes * (2 if route == "staged" else 0)
    # New direct data may be retained in HBM. Reserve time and bytes for promotions.
    promotion_bytes = (np.minimum(misses, cfg.slots)*cfg.exp if route == "direct"
                       else np.zeros_like(remote_bytes))
    # Add direct promotion cost once. Routed compute and activation/HBM hits may overlap.
    local_io = local_bytes / (cfg.bw * BW_EFF) * 1000
    promote = promotion_bytes / cfg.bw * 1000
    core = np.maximum(core_compute, local_io)
    layers = slice(cfg.dense, cfg.layers)
    if route == "staged":
        shared = base[layers, OPS.index("shared_expert")]
        free = np.maximum(0, shared[:, 5, None]*cfg.bw/1000 - shared[:, 7, None])
        overlap = np.minimum(shared[:, 0, None],
                             read_ms*np.minimum(1, free/np.maximum(1, remote_bytes)))
    else:
        overlap = np.minimum(base[layers, OPS.index("shared_expert"), 0, None], read_ms)
    wait = read_ms - overlap
    strongest = np.arange(cfg.ml), np.argmax(wait + np.maximum(promote, core), axis=1)
    a = base.copy()
    r = a[layers, OPS.index("routed_experts")]
    r[:, 0] = core_compute[strongest]
    r[:, 1] = local_io[strongest]
    r[:, 5] = np.maximum(core, promote)[strongest]
    r[:, 6] = flops[strongest]
    r[:, 7] = (local_bytes+promotion_bytes)[strongest]
    h = a[layers, OPS.index("hbf_exposed_wait")]
    h[:, 2] = read_ms[strongest]
    h[:, 4] = h[:, 5] = wait[strongest]
    h[:, 7] = native_hbm[strongest]
    h[:, 8] = h[:, 9] = remote_bytes[strongest]
    h[:, 10] = busy_ms[strongest]
    if cfg.n > 1:
        bw = (300 if cfg.n <= 8 else 25)*1e9
        transfer = 2*(np.log2(cfg.n)*.010 + assigned.max(axis=1)*(1-1/cfg.n)*2*cfg.h/bw*1000)
        comm = a[layers, OPS.index("comm")]
        comm[:, 3] += transfer
        comm[:, 5] += transfer
    ms = a[:, :, 5].sum()
    total_compute = base[:, :, 0].sum() + core_compute.sum()/cfg.n
    return a, dict(ms=float(ms), gpu_compute=float(total_compute), remote=float(remote_bytes.mean(axis=1).sum()),
                   hbm=float(base[:, :, 7].sum()+(local_bytes+native_hbm+promotion_bytes).mean(axis=1).sum()),
                   busy=float(busy_ms.mean(axis=1).sum()), wait=float(h[:, 4].sum()),
                   hits=int(hits.sum()), selected=int(selected.sum()))


def evaluate(archive, profiles, n, model_profile, phase, batch, route_sets):
    model = PROFILES[model_profile][0]
    bank = np.load(archive/f"{model_profile}-{phase}.npy",mmap_mode="r")
    width = batch * (CONTEXT if phase == "prefill" else 1)
    selections = None
    result = []
    for mode, route in route_sets:
        cfg = Deployment(MODELS, model, mode, phase, batch, n)
        row = dict(**cfg.layout(), profile=model_profile, zipf_alpha=PROFILES[model_profile][1],
                   context=CONTEXT, route=route, source="analytical", device_input="sim_burst_interpolation",
                   sla_ms=50 if phase == "decode" else 1000,
                   sla_pass=False, status="capacity_exceeded", samples=0)
        if not cfg.fits:
            result.append(row)
            continue
        if selections is None:
            selections = partition(bank, 0, width, cfg.e)
        supply, busy = profiles.get((model, int(cfg.bw / 1e9), route), (np.zeros(161), np.zeros(161)))
        base = cfg.base_rows()
        outputs = [forward(cfg, base, step, supply, busy, route)
                   for step in cache_steps(cfg, *selections)]
        details = [x[1] for x in outputs]
        times = [x["ms"] for x in details]
        mean = float(np.mean(times))
        p = "tpot" if phase == "decode" else "ttft"
        row.update(quantiles(times, p))
        mean_of = {key: float(np.mean([d[key] for d in details])) for key in details[0]}
        mean_op = np.mean([x[0] for x in outputs], axis=0)
        assert abs(mean_op[:, :, 5].sum() / mean - 1) < 1e-8
        hbmbw = mean_of["hbm"] / mean / 1e6
        hbfbw = mean_of["remote"] / mean / 1e6
        util = dict(gpu_util_time=mean_of["gpu_compute"]/mean,
                    gpu_util_flops=mean_of["gpu_compute"]/mean*COMPUTE_EFF,
                    hbm_bw_util=hbmbw/(cfg.bw/1e9), hbm_cap_util=cfg.alloc/cfg.cap,
                    hbf_bw_util=hbfbw/1536, hbf_busy_ratio=mean_of["busy"]/mean)
        assert all(0 <= v <= 1.0+1e-8 for v in util.values()), (cfg.layout(), util)
        row.update(**util, status="completed", samples=len(times), mean_ms=mean, rps=batch*1000/mean,
                   total_tps=width*1000/mean, tps_per_gpu=width*1000/mean/n,
                   sla_pass=row[f"{p}_p95_ms"] <= row["sla_ms"], hbf_avg_gbps=hbfbw,
                   hbm_avg_gbps=hbmbw, hbf_bytes_rank=mean_of["remote"],
                   expert_cache_hit_ratio=mean_of["hits"]/mean_of["selected"],
                   hbf_exposed_ratio=mean_of["wait"]/mean, hbf_exposed_ms=mean_of["wait"],
                   hbf_read_amp=1 if mean_of["remote"] else None)
        for i, op in enumerate(OPS):
            row["op_" + op + "_ms"] = mean_op[:, i, 5].sum()
        result.append(row)
    return result


def scan(archive, profiles_file, out, workers):
    start = monotonic()
    out.mkdir(parents=True)
    profiles = io_profiles(profiles_file)
    route_sets = [(mode, route) for mode in MODES for route in
                  (("hbm",) if mode == "pure_hbm" else ("direct", "staged"))]
    decode = [*product(DEGREES, PROFILES, ("decode",), (1, 4, 16, 28, 32, 37, 39, 48, 50, 64, 96, 128))]
    # One-card fine scan on both sides of the Qwen capacity and latency boundary.
    dense = product((1,), ("zipf12", "zipf06"), ("decode",), range(1, 129))
    prefill = product(DEGREES, PROFILES, ("prefill",), (1,))
    configs = list(dict.fromkeys([*decode, *dense, *prefill]))

    def run(item):
        return evaluate(archive, profiles, *item, route_sets)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(run, configs) for row in group]
    write_csv(out/"summary.csv", rows)
    write_json(out/"time.json", dict(total_actual_s=monotonic()-start, configs=len(rows),
                                    profile_sha256=digest(profiles_file)))
    print(f"Analytical frontier: {len(rows)} placements, {sum(row['sla_pass'] for row in rows)} meet SLA", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--profiles", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    scan(args.archives.resolve(), args.profiles.resolve(), args.out.resolve(), args.jobs)
