"""Score truncated LongBench replays with the original per-kernel A100 pairing."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from run import ROOT, archive

# The archived evaluator imports its sibling run.py by name.
from sys import modules
modules["run"] = archive
from evaluate import A100References, statistics, write_csv
from measurements import capture, node_key


PROBES = ROOT.parent / "v3-hbm-fidelity-20261203/runs"


def score(case, length, mode, references, profile):
    phases = capture(length)
    nodes = defaultdict(list)
    for row in archive.csv_rows(case / "model_nodes.csv"):
        nodes[int(row["step"])].append(row)
    assert nodes and len(nodes[0]) < len(phases["prefill"])
    breakdown = []
    for step, rows in nodes.items():
        phase = "decode" if step else "prefill"
        for i, (real_launch, simulated) in enumerate(zip(phases[phase][:len(rows)], rows, strict=True)):
            key = node_key(step, i, real_launch)
            _, _, layer, role = key
            assert (layer, role) == (int(simulated["layer"]), simulated["role"])
            paired = references.ncu.get(key, [])
            if not paired:
                continue
            reads, times = zip(*paired)
            sim_ms = (float(simulated["end_ns"])-float(simulated["start_ns"]))/1e6
            sim_bytes = int(simulated["hbm_local_read"])
            real_ms, time_mape = statistics(sim_ms, times)
            real_bytes, read_mape = statistics(sim_bytes, reads)
            breakdown.append(dict(input_tokens=length, mode=mode, phase=phase, step=step, layer=layer, role=role,
                sim_ms=sim_ms, a100_p50_ms=real_ms, latency_mape_pct=time_mape,
                sim_hbm_read_bytes=sim_bytes, a100_hbm_read_p50_bytes=real_bytes, read_mape_pct=read_mape,
                gpu_return_pace_gbps=profile.get(role, "") if phase == "decode" else ""))
    result = archive.load(case / "result.json")
    elapsed, rss = (case / "process.time").read_text().split()
    all_decode = [row for row in breakdown if row["phase"] == "decode" and row["role"] in {"qkv", "oproj", "down", "gate_up"}]
    measured_profiles = [row for row in all_decode if row["role"] != "qkv"]
    summary = dict(input_tokens=length, mode=mode, nodes=sum(len(v) for v in nodes.values()),
                   last_layer=int(nodes[0][-1]["layer"]), sim_only_s=result["sim_only_s"], total_wall_s=float(elapsed),
                   peak_rss_mb=int(rss)/1024, decode_gemm_time_mape_pct=mean(r["latency_mape_pct"] for r in all_decode),
                   three_profiled_gemms_mape_pct=mean(r["latency_mape_pct"] for r in measured_profiles))
    return summary, breakdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", nargs="+", type=int, choices=(2048, 4096), required=True)
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--case", action="append", nargs=3, metavar=("LENGTH", "MODE", "DIRECTORY"),
                        help="Score the supplied replay output directory against A100, without legacy A/B assertions")
    args = parser.parse_args()
    cases_by_length = defaultdict(dict)
    for length, mode, directory in args.case or ():
        if not length.isdecimal() or int(length) not in args.length:
            parser.error(f"--case length {length} must be included in --length")
        cases = cases_by_length[int(length)]
        if mode in cases:
            parser.error(f"Duplicate --case for {length} {mode}")
        cases[mode] = Path(directory).resolve()
    if args.case and (args.selective or set(cases_by_length) != set(args.length)):
        parser.error("Supply --case for every requested length, without --selective")
    summaries, operators = [], []
    for length in args.length:
        tag, layer = ("2k", 0) if length == 2048 else ("4k", 6)
        references = A100References(length)
        if args.case:
            cases = cases_by_length[length]
        else:
            cases = {"wave-weights": PROBES / f"{length}-layer{layer}/wave",
                     "split-k": ROOT / f"runs/splitk-{tag}/{length}/split-k",
                     "read-profile": ROOT / f"runs/profile-{tag}/{length}/read-profile"}
            if args.selective:
                cases["read-profile-selective"] = ROOT / f"runs/profile-selective-{tag}/{length}/read-profile"
        for mode, case in cases.items():
            rates = case / "decode_return_rates.txt"
            paces = dict(line.split() for line in rates.read_text().splitlines()) if rates.exists() else {}
            summary, nodes = score(case, length, mode, references, paces)
            if not args.case and mode == "wave-weights":
                base = {(r["phase"], r["step"], r["layer"], r["role"]): r for r in nodes}
            elif not args.case:
                for row in nodes:
                    key = row["phase"], row["step"], row["layer"], row["role"]
                    prior = base[key]
                    if row["phase"] == "prefill":
                        assert row["sim_hbm_read_bytes"] == prior["sim_hbm_read_bytes"]
                        assert abs(row["sim_ms"] - prior["sim_ms"]) < 1e-9
                    elif row["role"] in {"qkv", "oproj", "gate_up", "down"}:
                        assert row["sim_hbm_read_bytes"] == prior["sim_hbm_read_bytes"]
            summaries.append(summary)
            operators.extend(nodes)
    args.output.mkdir(parents=True)
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "operator_breakdown.csv", operators)


if __name__ == "__main__":
    main()
