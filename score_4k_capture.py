"""Pair newly collected LongBench device data with the original and revised 4K model."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sqlite3
from statistics import mean, median
from sys import modules

from run import ROOT, CHAIN, archive

modules["run"] = archive
from evaluate import statistics, write_csv
from measurements import COMPONENT, REQUEST, capture, node_key, signature


LENGTH = 4096
CASE = "t4096-d2"
STEPS, ORIGINAL_MEASURE = archive.CASES[LENGTH]


def verify_inputs(directory, mode):
    session = directory / f"gpu/final-{mode}"
    setup = archive.load(session / "setup.json")
    old = archive.load(archive.REFERENCE / ORIGINAL_MEASURE / "setup.json")
    case, = setup["cases"]
    prompt = directory / "config" / case["prompt"]
    assert (case["id"], case["input_tokens"], case["decode_steps"]) == (CASE, LENGTH, STEPS)
    assert sha256(prompt.read_bytes()).hexdigest() == case["sha256"]
    assert setup["gpu_name"] == old["gpu_name"] == "NVIDIA A100 80GB PCIe"
    assert setup["settings"] == old["settings"]

    def ids(location):
        return {r["rid"]: r["output_ids"] for r in archive.jsonl(location / "requests.jsonl")
                if r["rid"].startswith(CASE + "-")}

    assert len(ids(session)) == 5 and ids(session) == ids(archive.REFERENCE / ORIGINAL_MEASURE)
    return session


def read_timeline(directory, phases):
    session = verify_inputs(directory, "timeline")
    path = session / "forward.sqlite"
    by_step = {}
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        names = dict(db.execute("SELECT id, value FROM StringIds"))
        calls = {}
        for kind in ("RUNTIME", "DRIVER"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table in tables:
                for corr, start, owner in db.execute(f"SELECT correlationId, start, globalTid FROM {table}"):
                    calls[corr] = min(calls.get(corr, (start, owner)), (start, owner))
        records = defaultdict(list)
        for kind, cols in (("KERNEL", "shortName, gridX, gridY, gridZ, blockX, blockY, blockZ"),
                           ("MEMCPY", "bytes"), ("MEMSET", "bytes")):
            for begin, end, corr, label, *dimensions in db.execute(
                    f"SELECT start, end, correlationId, {cols} FROM CUPTI_ACTIVITY_KIND_{kind}"):
                if corr in calls:
                    host, owner = calls[corr]
                    sig = (kind, names[label] if kind == "KERNEL" else label, *dimensions)
                    records[owner].append((begin, end, host, sig))
        for start, end, owner, label in db.execute(
                "SELECT start, end, globalTid, text FROM NVTX_EVENTS WHERE text LIKE ? AND end IS NOT NULL",
                (f"HBFCASE|{CASE}-%",)):
            rid, phase, ordinal = REQUEST.fullmatch(label).groups()
            step = 0 if phase == "P" else int(ordinal)
            template = phases["prefill" if step == 0 else "decode"]
            rows = sorted(r for r in records[owner] if start <= r[2] < end)
            if [r[3] for r in rows] != [signature(n) for n in template]:
                raise ValueError(f"Different kernel launches in {label}")
            by_step[rid, step] = [(a, b, (host-start)/1e6) for a, b, host, _ in rows]
    assert len(by_step) == 5*(1+STEPS)
    events = {(r["rid"], (0 if r["phase"] == "P" else r["step"])): float(r["ms"])
              for r in archive.jsonl(session / "forwards.jsonl")}
    assert events.keys() == by_step.keys()
    return by_step, events


def read_held_out(directory, phases):
    session = verify_inputs(directory, "counter")
    launches = {phase: {(node["layer"], node["role"]): (i, node) for i, node in enumerate(nodes)}
                for phase, nodes in phases.items()}
    seen_packs = Counter()
    output = defaultdict(dict)
    with (session / "counters.csv").open() as stream:
        for row in csv.DictReader(line for line in stream if line.startswith('"')):
            tags = " ".join(v for k, v in row.items() if k and "Range" in k)
            request, component = REQUEST.search(tags), COMPONENT.search(tags)
            if request is None or component is None:
                continue
            rid, marker, index = request.groups()
            step = 0 if marker == "P" else int(index)
            phase = "prefill" if step == 0 else "decode"
            layer, role = int(component[1]), component[2]
            kernel = row["Kernel Name"]
            if role == "attention":
                if "store_kvcache_kernel" in kernel:
                    role = "kv_store"
                elif kernel == "_fwd_kernel":
                    role = "prefill_attention"
                elif "elementwise_kernel" in kernel:
                    role = ("kv_pack_k", "kv_pack_v")[seen_packs[rid, step, layer]]
                    seen_packs[rid, step, layer] += 1
                else:
                    role = {"_fwd_grouped_kernel_stage1": "decode_attention_tiles",
                            "_fwd_kernel_stage2": "decode_attention_reduce"}[kernel]
            i, node = launches[phase][layer, role]
            assert node["kernel"] in kernel and node["grid"] == list(literal_eval(row["Grid Size"]))
            assert node["block"] == list(literal_eval(row["Block Size"]))
            group = output[node_key(step, i, node)]
            assert rid.startswith(CASE + "-") and rid not in group
            group[rid] = (int(row["dram__bytes_read.sum"].replace(",", "")),
                          int(row["gpu__time_duration.sum"].replace(",", ""))/1e6)
    assert len(output) == 66
    assert all(len(r) == 5 for r in output.values()) and {key[2] for key in output} == {1, 2, 3}
    return {k: list(v.values()) for k, v in output.items()}


def summarize(runs, output, counters_only, timeline, counters):
    phases = capture(LENGTH)
    hardware, events = ({}, {}) if counters_only else read_timeline(timeline, phases)
    reads = read_held_out(counters, phases)
    operators, totals = [], []
    for mode, case in runs.items():
        result = archive.load(case / "result.json")
        steps = defaultdict(list)
        for node in archive.csv_rows(case / "model_nodes.csv"):
            if node.get("hbm_local_read") and node.get("host_wait_ns"):
                steps[int(node["step"])].append(node)
        if ({int(row["step"]): int(row["nodes"]) for row in result["steps"]} !=
                {step: len(rows) for step, rows in steps.items()} or set(steps) != set(range(STEPS+1))):
            raise ValueError(f"Replay ledger does not match the completed 4K run at {case}")
        for step, rows in steps.items():
            phase = "prefill" if step == 0 else "decode"
            selected = [key for key in hardware if key[1] == step]
            reference = [hardware[key] for key in selected]
            if reference and len(rows) == len(phases[phase]):
                elapsed = [events[k] for k in selected]
                sums = [sum((b-a)/1e6 for a, b, _ in seq) for seq in reference]
                device = sum(float(r["end_ns"])-float(r["start_ns"]) for r in rows)/1e6
                idle = sum(float(r["host_wait_ns"]) for r in rows)/1e6
                totals.append(dict(mode=mode, step=step, phase=phase, sim_kernel_ms=device, sim_host_wait_ms=idle,
                                   profiled_a100_p50_ms=median(elapsed), profiled_a100_p50_kernel_sum_ms=median(sums),
                                   profiled_a100_p50_other_ms=median(e-s for e,s in zip(elapsed, sums, strict=True))))
            for i, (real, sim) in enumerate(zip(phases[phase][:len(rows)], rows, strict=True)):
                key = node_key(step, i, real)
                assert (int(sim["layer"]), sim["role"]) == key[2:]
                paired = reads.get(key, [])
                if counters_only and not paired:
                    continue
                modeled = (float(sim["end_ns"])-float(sim["start_ns"]))/1e6
                real_latency = ([elapsed for _, elapsed in paired] if counters_only else
                                [(seq[i][1]-seq[i][0])/1e6 for seq in reference])
                t, t_error = statistics(modeled, real_latency)
                simulated_reads = int(sim["hbm_local_read"])
                byte_count, byte_error = statistics(simulated_reads, [count for count, _ in paired])
                operators.append(dict(mode=mode, step=step, phase=phase, layer=key[2], node=i, role=key[3],
                                      sim_ms=modeled, profiled_a100_p50_ms=t, time_mape_pct=t_error,
                                      time_source="ncu" if counters_only else "nsys",
                                      sim_hbm_read_bytes=simulated_reads, a100_hbm_read_p50_bytes=byte_count,
                                      read_mape_pct=byte_error))
    groups = defaultdict(list)
    for row in operators:
        groups[row["mode"], row["phase"], row["role"]].append(row)
    metrics = []
    for (mode, phase, role), rows in groups.items():
        pair = [r for r in rows if r["read_mape_pct"] != ""]
        metrics.append(dict(mode=mode, phase=phase, role=role, nodes=len(rows), read_pairs=len(pair),
                            profiled_time_mape_pct=mean(r["time_mape_pct"] for r in rows),
                            signed_kernel_delta_sum_ms=sum(r["sim_ms"]-r["profiled_a100_p50_ms"] for r in rows),
                            a100_read_mape_pct=mean(r["read_mape_pct"] for r in pair) if pair else ""))
    output.mkdir(parents=True)
    write_csv(output / "operator_breakdown.csv", operators)
    write_csv(output / "operator_summary.csv", metrics)
    if totals:
        write_csv(output / "summary.csv", totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    paths = {"coverage": ("initial", "coverage"), "read-profile": ("full-profile", "read-profile"),
             "coverage-profile": ("combined", "coverage-profile"),
             "coverage-profile-selective": ("combined-selective", "coverage-profile"),
             "attention-trace": ("attention-4k", "attention-trace")}
    parser.add_argument("--mode", action="append", choices=paths, default=[])
    parser.add_argument("--run", action="append", nargs=2, metavar=("MODE", "DIRECTORY"),
                        help="Score the given 4K replay output directory")
    parser.add_argument("--timeline-dir", type=Path, default=ROOT / "4k-hardware-timeline")
    parser.add_argument("--counters-dir", type=Path, default=ROOT / "4k-hardware-counters")
    parser.add_argument("--counters-only", action="store_true")
    args = parser.parse_args()
    runs = {} if args.run else {"wave-weights": CHAIN / "runs/wave-weights/4096/wave-weights"}
    for mode in args.mode:
        root, case = paths[mode]
        runs[mode] = ROOT / "runs" / root / str(LENGTH) / case
    for mode, case in args.run or ():
        if mode in runs:
            parser.error(f"Duplicate replay mode {mode}")
        runs[mode] = Path(case).resolve()
    summarize(runs, args.output, args.counters_only, args.timeline_dir.resolve(), args.counters_dir.resolve())


if __name__ == "__main__":
    main()
