"""Timed expert-burst profiles measured by the exact scenario device worker."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
import random
from time import monotonic

from common import digest, write_csv, write_json
from replay import FS_PER_MS, MIB, Plan

COUNTS = (1, 2, 4, 8, 16)


def measure(out, model, expert_mib, width, route, count):
    key = f"{model}-{width}-{route}-{count}"
    base = out / key
    cap = 80_000_000_000 if width == 1766 else 40_000_000_000
    expert = expert_mib * MIB
    offsets = random.Random(20261208).sample(range(128), count)
    spans = [(offset * expert, expert) for offset in sorted(offsets)]
    values = []
    for run in (1, 2):
        plan = Plan(route, 128 * expert, expert, 0, count * expert,
                    hbm_capacity=cap, hbm_gbps=width, object_bytes=expert, stream_remote=True)
        plan.spans("R", spans)
        folder = base / f"run-{run}"
        jobs, stats, record = plan.run(folder)
        assert stats["hbf_bytes"] == expert * count
        assert stats["sdk_128kib"] > 0
        values.append((jobs, stats, record))
    assert values[0][:2] == values[1][:2]
    hashes = {name: digest(base / "run-1" / name) for name in ("plan.txt", "jobs.csv", "counters.csv")}
    assert hashes == {name: digest(base / "run-2" / name) for name in hashes}
    jobs, stats, timing = values[0]
    row = dict(model=model, hbm_gbps=width, route=route, experts=count, expert_bytes=expert,
               source="sim", read_ms=jobs[0]["ready_fs"]/FS_PER_MS,
               busy_ms=stats["sdk_active_fs"]/FS_PER_MS, file_pairs=len(hashes),
               sim_only_s=timing["sim_only_s"], total_wall_s=timing["total_wall_s"],
               peak_rss_mb=timing["peak_rss_mb"], **stats)
    write_json(base / "repeat.json", hashes)
    return row


def run(out, workers):
    started = monotonic()
    out.mkdir(parents=True)
    configs = [(model, expert, width, route, count)
               for (model, expert), width, route, count in
               itertools.product((("qwen", 9), ("deepseek", 45)), (1766, 883),
                                 ("staged", "direct"), COUNTS)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda x: measure(out, *x), configs))
    write_csv(out / "summary.csv", rows)
    write_json(out / "time.json", dict(total_actual_s=monotonic()-started, n_configs=len(rows)))
    print(f"Native expert-burst calibration: {len(rows)} points, repeated in isolation", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.out.resolve(), args.jobs)
