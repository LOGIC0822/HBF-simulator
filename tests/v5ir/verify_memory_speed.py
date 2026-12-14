"""Exercise v5 row admission, grouped HBM completion and slot reuse.

Run with a pre-optimization worker and a newly built worker. Uses no GPU.
"""
import argparse
import csv
from pathlib import Path
import subprocess

from verify_pipeline import plan, compute


def workload(route, *, stripe=256, quantum=256, row=128, passes=1,
             window=1, credits=1, receiver=32, shared=False, in_flight=0):
    # A is read by every CTA. The two loads of A may merge or hit.
    # B has one reader per row unless the test requests a shared or warm B.
    ops = ["0 LOAD A 0 0 0 1\n65536 128 1 0",
           f"0 LOAD B 0 0 0 1\n0 {row} 8 256",
           "0 LOAD A 0 0 0 1\n65536 128 1 0",
           compute(7, 0, 1, 2), "0 STORE C 0 0 1 1 3\n131072 128 1 0"]
    n = 32
    lines = plan(ops, tiles=n, sms=16, slots=2, credits=credits, route=route).splitlines()
    lines[:4] = [f"v5-worker-2 {route} {passes} {n}", "65536 4096", "0 65536", "131072 4096"]
    lines[5] = f"41943040 193.84100198412696 5760.0 {window} 4 {window}"
    lines[6] = f"1766 191 {in_flight}"
    lines[7] = f"8 {stripe} {quantum} 1 8 8 xor {window * 128}"
    lines[12] = f"4 131072 {receiver} 256 33554432"
    for i in range(n):
        # Pairs share rows in the general mergeable path.
        lines[14 + i] = f"0 {(i//2 if shared else i) * 2048} {i * 128}"
    return "\n".join(lines) + "\n"


def cases():
    for route in ("local", "direct", "staged"):
        yield route + "_small", workload(route)
        yield route + "_warm", workload(route, passes=2, window=2, credits=2, receiver=128)
        yield route + "_merge", workload(route, shared=True, credits=3, receiver=256)
    yield "four_groups", workload("local", stripe=32, window=4)
    yield "four_grants", workload("local", quantum=32, window=4)
    yield "partial_row", workload("local", row=64, stripe=32, receiver=64)
    yield "bounded_wire", workload("local", in_flight=1, stripe=64)
    yield "wide_receiver", workload("local", credits=32, receiver=4096, window=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "worker", "out"):
        ap.add_argument("--" + field, required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "report.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "passes", "single_use_rows", "device_reads", "logical_bytes",
                         "summary_equal", "trace_equal"])
        for case, content in cases():
            root = args.out / case
            for tag in ("baseline", "worker"):
                d = root / tag
                d.mkdir(parents=True)
                (d / "plan.txt").write_text(content)
                with (d / "run.log").open("w") as log:
                    subprocess.run([getattr(args, tag).resolve()], cwd=d, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=30)
            for name in ("summary.csv", "events.csv"):
                if (root / "baseline" / name).read_bytes() != (root / "worker" / name).read_bytes():
                    raise AssertionError((case, name))
            counters = dict(x.split("=") for x in (d / "run.log").read_text().splitlines()[-1].split())
            with (d / "summary.csv").open() as table:
                rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(table)]
            assert len(rows) == (2 if case.endswith("_warm") else 1)
            single = int(counters["single_use_rows"])
            assert single == (0 if case.endswith(("_warm", "_merge")) else 256)
            for row in rows:
                assert row["gpu_return_B"] == row["read_B"] == 32*(256+8*(64 if case == "partial_row" else 128))
                assert row["read_B"] == row["hit_B"] + row["miss_B"] + row["merged_B"]
                assert row["write_B"] == row["hbm_write_B"] == 4096
                assert row["hbf_read_B"] == row["hbf_submitted"] * 4096
                assert row["elapsed_fs"] == row["drained_fs"]
            if len(rows) > 1:
                assert rows[1]["miss_B"] == 0
            writer.writerow([case, len(rows), single, sum(s["hbf_submitted"] for s in rows),
                             sum(s["read_B"] for s in rows), 1, 1])
            f.flush()


if __name__ == "__main__":
    main()
