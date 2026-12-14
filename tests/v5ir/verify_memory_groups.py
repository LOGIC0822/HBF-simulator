"""Compare aggregated publishing with the frozen per-request v5 worker."""
import argparse
import csv
from pathlib import Path
import random
import subprocess

from verify_memory_speed import workload
from verify_pipeline import compute, plan


def cases():
    # Deliberately create coincident channel grants. Then perturb independent
    # clocks, arrival gaps and queue limits. Preserve actual data dependencies.
    rng = random.Random(5017)
    for i in range(48):
        route = ("local", "local", "direct", "staged")[i % 4]
        window = (1, 4, 8)[i // 4 % 3]
        credits = rng.choice([1, 2, 32, 876])
        size = rng.choice([32, 64, 128])
        width = rng.choice([32, 256, 4096])
        shared = i // 12 % 2 == 1
        n = 2 if i >= 24 else 1
        lines = workload(route, passes=n, window=window, row=size, shared=shared,
                         credits=credits, receiver=width).splitlines()
        lines[4] = f"{rng.choice([8, 16, 32])} {rng.choice([1000000000, 1410000000])} 2 1 1 16 32 1 4096 161"
        lines[6] = f"{rng.choice([128, 1766])} {rng.choice([0, 7, 191])} 0"
        groups = rng.choice([1, 4, 8])
        stripe = rng.choice([32, 128, 256])
        quantum = rng.choice([32, 128, 256])
        mapping = rng.choice(["linear", "xor"])
        if i in (0, 12, 24, 36):
            lines[6] = "128 7 0"
            groups, stripe, quantum, mapping = 8, 256, 256, "xor"
        lines[7] = f"{groups} {stripe} {quantum} 2 8 8 {mapping} {window*128}"
        lines[8] = f"{rng.choice([32, 2800])} {rng.choice([0, 10])} {credits}"
        lines[12] = f"4 131072 {width} {rng.choice([256,4096,8192])} 33554432"
        yield f"{route}-{i:02}", "\n".join(lines) + "\n"

    # Two independent weights in each 256 B stripe map to the same Slice.
    # With one descriptor per Slice the second lookup must wait. Adjacent
    # stripes are on distinct channels, so several credits return together.
    for mapping in ("linear", "xor"):
        text = plan(["0 LOAD B 0 0 0 1\n0 128 1 0", "0 LOAD B 0 0 0 1\n128 128 1 0",
                     compute(8, 0, 1)], tiles=32, sms=32, credits=4)
        lines = text.splitlines()
        lines[1:4] = ["8192 4096", "0 8192", "12288 4096"]
        lines[5:8] = ["41943040 193.84100198412696 5760.0 1 4 1", "128 7 0",
                      f"8 256 256 2 8 8 {mapping} 128"]
        for i in range(32):
            lines[14+i] = f"0 {i*256} 0"
        yield f"descriptors-{mapping}", "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "worker", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    counters = ["batched_hbm_grants", "batched_slice_rows", "batched_descriptor_wakes"]
    exercised = set()
    with (args.out / "comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["case", "baseline_events", "worker_events", *counters, "equal"])
        for name, plan in cases():
            path = args.out / name
            logs = {}
            for tag in ("baseline", "worker"):
                d = path / tag
                d.mkdir(parents=True)
                (d / "plan.txt").write_text(plan)
                with (d / "run.log").open("w") as log:
                    subprocess.run([getattr(args, tag).resolve()], cwd=d, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=30)
                logs[tag] = dict(t.split("=") for t in (d / "run.log").read_text().splitlines()[-1].split())
            for file in ("events.csv", "summary.csv"):
                if (path / "baseline" / file).read_bytes() != (path / "worker" / file).read_bytes():
                    raise AssertionError((name, file))
            for key in ("port_events", "group_stalls", "direction_switches", "peak_descriptors",
                        "peak_fills", "peak_fill_bytes", "reserved_returns", "packed_fills"):
                if logs["baseline"][key] != logs["worker"][key]:
                    raise AssertionError((name, key, logs))
            counts = [int(logs["worker"][key]) for key in counters]
            exercised.update(key for key, n in zip(counters, counts) if n)
            w.writerow([name, logs["baseline"]["events"], logs["worker"]["events"], *counts, 1])
            f.flush()
    if exercised != set(counters):
        raise AssertionError(("unexercised", set(counters) - exercised))


if __name__ == "__main__":
    main()
