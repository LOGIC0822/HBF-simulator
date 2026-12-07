"""Independent process pairs for the end-to-end MoE memory replay."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import itertools
from pathlib import Path
import sys
import time

from common import ROOT, execute, read_csv, write_csv, write_json
from moe import Case

HBM = "pure_hbm"
ADD = "hbm_plus_hbf"
REPLACE = "hbm_replace_hbf"
SCRIPT = ROOT / "scenarios/moe.py"
COMPARE = ("plan.txt", "jobs.csv", "counters.csv", "expert_groups.csv", "operator_breakdown.csv", "stdout.log")


def main_matrix():
    configs = [
        (Case("zipf12", "decode", 37, HBM, 1, "hbm"), 20),
        (Case("zipf12", "decode", 37, ADD, 1, "staged"), 20),
        (Case("zipf12", "decode", 39, HBM, 1, "hbm"), 20),
        (Case("zipf12", "decode", 39, ADD, 1, "staged"), 20),
        (Case("zipf12", "decode", 39, ADD, 1, "direct"), 20),
        (Case("zipf06", "decode", 39, ADD, 1, "staged"), 20),
        (Case("zipf06", "decode", 39, ADD, 1, "direct"), 20),
        (Case("zipf12", "decode", 48, ADD, 1, "staged"), 6),
        (Case("zipf06", "decode", 48, ADD, 1, "staged"), 6),
        (Case("zipf12", "prefill", 1, HBM, 1, "hbm"), 20),
        (Case("zipf12", "prefill", 1, REPLACE, 2, "staged"), 20),
        (Case("grouped", "prefill", 1, HBM, 8, "hbm"), 20),
        (Case("grouped", "prefill", 1, ADD, 4, "staged"), 1),
        (Case("grouped", "decode", 16, HBM, 8, "hbm"), 20),
        (Case("grouped", "decode", 16, ADD, 8, "direct"), 20),
        (Case("grouped", "decode", 4, ADD, 4, "staged"), 4),
        (Case("grouped", "decode", 4, REPLACE, 8, "staged"), 4),
    ]
    configs.extend((Case("zipf12", "decode", 28, REPLACE, 2, route, rank=rank), 20)
                   for route, rank in itertools.product(("staged", "direct"), (0, 1)))
    return configs


def policy_matrix():
    configs = []
    for profile in ("zipf12", "zipf06"):
        base = Case(profile, "decode", 39, ADD, 1, "staged")
        configs += [(replace(base, cache=cache), 8) for cache in ("global", "per-layer", "oracle")]
        configs += [(replace(base, prefetch=prefetch), 8) for prefetch in ("none", "k1", "k2", "k4", "oracle")]
        configs += [(replace(base, startup="cold", batch=1, mode=REPLACE), 6)]
    return configs


def boundary_matrix():
    configs = []
    for profile, batches in (("zipf12", (56, 57)), ("zipf06", (41, 42))):
        for batch in batches:
            base = Case(profile, "decode", batch, ADD, 1, "staged")
            configs += [(base, 4), (replace(base, prefetch="k2"), 4)]
        cold = Case(profile, "decode", 1, REPLACE, 1, "staged")
        configs.append((cold, 6))
    return configs


def native_frontier_matrix():
    # These points bracket the device-modeled SLA after the conservative scan.
    return [(Case(profile, "decode", batch, ADD, 1, "staged", prefetch=policy), 3)
            for profile, batches in (("zipf12", (72, 80)), ("zipf06", (56, 64)))
            for batch, policy in itertools.product(batches, ("intra", "k2"))]


def ablation_matrix():
    configs = []
    for base in (Case("zipf12", "decode", 39, ADD, 1, "staged"),
                 Case("zipf12", "decode", 39, ADD, 1, "direct"),
                 Case("zipf12", "decode", 28, REPLACE, 2, "staged"),
                 Case("zipf06", "decode", 39, ADD, 1, "staged")):
        configs += [(replace(base, max_kib=cap, prime=prime), 4)
                    for cap, prime in ((4, True), (128, True), (128, False))]
    return configs


def replay_pair(root, archives, case, samples):
    label = case.name
    folders = [root / label / f"run-{run}" for run in (1, 2)]
    results = []
    for folder in folders:
        run = folder / "worker"
        flags = ["--archive", archives, "--out", run, "--profile", case.profile, "--phase", case.phase,
                 "--batch", case.batch, "--mode", case.mode, "--tp", case.tp, "--rank", case.rank,
                 "--route", case.route, "--cache", case.cache, "--prefetch", case.prefetch,
                 "--startup", case.startup, "--max-kib", case.max_kib, "--samples", samples]
        if not case.prime:
            flags.append("--no-prime")
        trace = archives / f"{case.profile}-{case.phase}.npy"
        result = execute(folder, [sys.executable, "-B", SCRIPT, *flags], timeout=1800,
                         inputs=(SCRIPT, trace), outputs=(run / "metrics.json",))
        results.append(result)
    metrics = folders[0] / "worker/metrics.json"
    if not metrics.exists():
        return dict(**vars(case), case=label, status="capacity_exceeded", samples=0)
    import json
    row1, row2 = [json.loads((run / "worker/metrics.json").read_text()) for run in folders]
    differences = {key for key in row1 if row1[key] != row2[key]}
    assert differences <= {"sim_only_s", "total_wall_s", "peak_rss_mb"}, (label, differences)
    files = [Path("worker") / name for name in COMPARE]
    files.append(Path("stdout.log"))
    cmd = ["sha256sum", *[root / label / run / suffix for run in ("run-1", "run-2") for suffix in files]]
    from subprocess import check_output
    raw = check_output(cmd, text=True)
    (root / label / "sha256.txt").write_text(raw)
    hashes = [line.split()[0] for line in raw.splitlines()]
    assert hashes[:len(files)] == hashes[len(files):], label
    write_json(root / label / "repeat.json", dict(case=label, exact_pair_files=[str(x) for x in files],
                                                  n_files=len(files), hashes=hashes[:len(files)]))
    row1.update(repeat_files=len(files), two_run_total_s=sum(x["total_wall_s"] for x in results),
                two_run_max_mb=max(x["peak_rss_mb"] for x in results),
                source_scope="end_to_end" if case.tp == 1 else "one_rank_with_modeled_collectives")
    print(label, "matched", len(files), f"files, {row1['two_run_total_s']:.2f}s", flush=True)
    return row1


def run_matrix(output, archives, matrix, jobs):
    started = time.monotonic()
    output.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(replay_pair, output, archives, case, samples) for case, samples in matrix]
        rows = []
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except BaseException:
                for job in futures:
                    job.cancel()
                raise
    rows.sort(key=lambda row: row["case"])
    write_csv(output / "summary.csv", rows)
    write_json(output / "time.json", dict(total_actual_s=time.monotonic()-started, n_configs=len(matrix)))
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--matrix", choices=("main", "policy", "boundary", "native-frontier", "ablation"), required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    selection = {"main": main_matrix, "policy": policy_matrix, "boundary": boundary_matrix, "native-frontier": native_frontier_matrix, "ablation": ablation_matrix}
    run_matrix(args.out.resolve(), args.archives.resolve(), selection[args.matrix](), args.jobs)
