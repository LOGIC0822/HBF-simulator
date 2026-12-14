"""Differential checks for v5 analytical segments, split/join and actual returns."""
import argparse
import csv
from pathlib import Path
import random
import re
import subprocess


def compute(work, *deps, engine="MATMUL"):
    return f"0 {engine} - 0 {work} {len(deps)} 0" + "".join(f" {d}" for d in deps)


def plan(ops, tiles=1, sms=1, slots=1, hz=1000000000, logged=None, route="local", credits=876):
    if logged is None:
        logged = tiles
    rows = [f"v5-worker-2 {route} 1 {logged}", "4096 4096", "0 4096", "8192 4096",
            f"{sms} {hz} {slots} 1 1 16 32 1 4096 161",
            "41943040 193.84100198412696 5760.0 64 16 64", "1766 191 0",
            "8 256 256 32 8 8 xor 4096", f"2800.0 10.0 {credits}",
            "1527.8 20 8", "3000 0 16", "3000 0 0", "32 131072 4194304 4194304 33554432",
            f"{tiles} 1 {len(ops)}"]
    rows.extend(" ".join([str(128 * i)] * 3) for i in range(tiles))
    return "\n".join(rows + ops) + "\n"


def buffer_example(delay):
    # Scalar tasks inject controlled input-ready times. Reuse A/B only after
    # the corresponding dot has retired. No physical HBM latency is assumed.
    def ready(us, *deps):
        return compute(us * 1000, *deps, engine="ELEMENTWISE")
    return plan([ready(4), ready(4, 0), compute(6000, 0), compute(6000, 1, 2),
                 ready(delay, 1, 2), ready(4, 4, 3), compute(6000, 4, 3), compute(6000, 5, 6)])


def cases():
    yield "buffers", buffer_example(4)
    yield "late", buffer_example(13)
    chain = [compute(13)] + [compute(i % 7 + 1, i - 1) for i in range(1, 128)]
    yield "quiet", plan(chain, logged=0)
    yield "fractional", plan(chain, hz=1410000000)
    yield "lockstep", plan(chain, tiles=8, sms=8)
    yield "shared", plan(chain, tiles=8, sms=2, slots=4)
    yield "fork", plan([compute(2), compute(9, 0), compute(4, 0), compute(2, 1, 2)])
    # A new SM service profile is allowed only after each member's own load.
    stagger = ["0 LOAD B 0 0 0 1\n0 128 1 0", compute(100), compute(300, 0, 1)]
    stagger += [compute(300, i - 1) for i in range(3, 10)]
    for route in ("local", "direct", "staged"):
        yield route, plan(stagger, tiles=16, sms=16, route=route)
    yield "one_credit", plan(stagger, tiles=16, sms=16, credits=1)
    # Real HBM returns straddle the 398 ns accumulation boundary. A later
    # independent scalar result makes all members eligible together again.
    split = [stagger[0], compute(1200, engine="ELEMENTWISE"), compute(198),
             compute(200, 2), compute(300, 0, 3), compute(300, 4),
             compute(300, 1, 5), compute(300, 6)]
    yield "split_join", plan(split, tiles=16, sms=16)
    # Exercise ties, non-serial compute, long dependent runs, side loads, and
    # changes of SM residency. A fixed seed keeps every failure reproducible.
    rng = random.Random(702)
    for k in range(20):
        ops = []
        for i in range(35):
            deps = set()
            if i and rng.random() < 0.88:
                deps.add(i - 1)
            if i and rng.random() < 0.35:
                deps.add(rng.randrange(i))
            if rng.random() < 0.15:
                suffix = "".join(f" {d}" for d in sorted(deps))
                ops.append(f"0 LOAD A 0 0 {len(deps)} 1{suffix}\n4096 128 1 0")
            else:
                engine = "ELEMENTWISE" if rng.random() < 0.2 else "MATMUL"
                ops.append(compute(rng.randrange(1, 35), *sorted(deps), engine=engine))
        yield f"dag{k:02}", plan(ops, tiles=8, sms=1 << (k % 4), slots=1 + k % 2,
                                hz=[1410000000, 1000000000][k % 2], logged=k % 9)


def check(name, dest):
    log = (dest / "run.log").read_text()
    stats = {key: int(val) for key, val in re.findall(r"\b(\w+)=(\d+)", log)}
    with (dest / "events.csv").open() as f:
        events = list(csv.DictReader(f))
    with (dest / "summary.csv").open() as f:
        summary = next(csv.DictReader(f))
    if name in ("buffers", "late"):
        late = name == "late"
        ready = [4, 8, 23, 27] if late else [4, 8, 14, 20]
        starts = [4, 10, 23, 29] if late else [4, 10, 16, 22]
        us = 10**9
        assert [int(e["done_fs"]) for e in events if e["kind"] == "ELEMENTWISE"] == [x*us for x in ready]
        assert [int(e["enqueue_or_service_fs"]) for e in events if e["kind"] == "MATMUL"] == [x*us for x in starts]
        assert int(summary["elapsed_fs"]) == (starts[-1] + 6)*us
    elif name == "quiet":
        assert stats["silent_steps"] == 127 and stats["sm_grants"] == 1
    elif name == "fractional":
        assert stats["sm_grants"] == 1 and len(events) == 128
    elif name == "lockstep":
        assert stats["same_time_members"] == 7 * 128 and stats["max_members"] == 8
        assert stats["compute_publications"] == 128 and len(events) == 8 * 128
    elif name == "shared":
        assert stats["shared_sm_grants"] > 0
    elif name == "fork":
        assert stats["sm_grants"] == stats["compute_ops"]
    elif name == "split_join":
        at = {(e["tile"], e["event"]): e for e in events}
        starts = set()
        for tile in map(str, range(16)):
            loaded = int(at[tile, "0"]["done_fs"])
            first = int(at[tile, "4"]["enqueue_or_service_fs"])
            assert first == max(398000000, loaded)
            starts.add(first)
            assert int(at[tile, "6"]["enqueue_or_service_fs"]) == 1200000000
        assert 398000000 in starts and max(starts) > 398000000
        assert stats["group_joins"] >= 3 * 15 and stats["max_members"] == 16
    elif name in ("local", "direct", "staged", "one_credit"):
        assert stats["dependency_cuts"] >= 16 and stats["group_joins"] > 0
        loads = {e["tile"]: int(e["done_fs"]) for e in events if e["kind"] == "LOAD"}
        starts = {e["tile"]: int(e["enqueue_or_service_fs"]) for e in events if e["event"] == "2"}
        assert len(set(loads.values())) > 1 and starts == loads
        assert int(summary["gpu_return_B"]) == 16*128
        assert int(summary["hbf_submitted"]) == (0 if name in ("local", "one_credit") else 1)
        if name == "one_credit":
            assert stats["max_return_run"] <= 1
    keys = ("compute_ops", "sm_grants", "group_joins", "max_members", "silent_steps",
            "dependency_cuts", "compute_publications", "same_time_members", "return_runs", "max_return_run")
    return dict(case=name, elapsed_fs=summary["elapsed_fs"], **{k: stats[k] for k in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("worker", "baseline", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "checks.csv").open("w") as f:
        writer = None
        for name, text in cases():
            root = args.out / name
            for tag in ("baseline", "worker"):
                dest = root / tag
                dest.mkdir(parents=True)
                (dest / "plan.txt").write_text(text)
                with (dest / "run.log").open("w") as log:
                    subprocess.run([getattr(args, tag).resolve()], cwd=dest, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=30)
            for output in ("events.csv", "summary.csv"):
                assert (root / "baseline" / output).read_bytes() == (root / "worker" / output).read_bytes(), (name, output)
            row = check(name, root / "worker")
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
