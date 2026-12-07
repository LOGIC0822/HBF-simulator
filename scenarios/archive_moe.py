"""Replay the original captured-route MoE comparison on the dev backend."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from common import digest, read_csv, write_csv, write_json
from kv import archived_plan
from replay import FS_PER_MS


def run(out, legacy, jobs):
    start = monotonic()
    out.mkdir(parents=True)
    cases = [(old, setup) for old in read_csv(legacy/"comparison.csv")
             for setup in (("legacy_ports", "full") if old["tier"] == "staged" else ("full",))]

    def measure(case):
        old, setup = case
        plan_path = legacy/"cases"/old["case"]/"native_plan.txt"
        plan = archived_plan(plan_path, setup)
        plan.object_bytes = 9 << 20
        _, stats, timing = plan.run(out/old["case"]/setup)
        old_ms = float(old["supply_ms"])
        ms = stats["ready_fs"]/FS_PER_MS
        assert stats["hbf_bytes"] == int(old["device_read_bytes"]), (old["case"], stats["hbf_bytes"])
        return dict(source="sim", comparison="matched archived routes", case=old["case"], tier=plan.tier,
                    setup=setup, cache_experts=int(old["cache_experts"]), selected=int(old["selected"]),
                    old_source="sim", old_supply_ms=old_ms, new_supply_ms=ms,
                    change_pct=(ms/old_ms-1)*100, sdk_4kib=stats["sdk_4kib"], sdk_128kib=stats["sdk_128kib"],
                    mapped_source_sha256=digest(plan_path), hbf_read_bytes=stats["hbf_bytes"],
                    **{key: timing[key] for key in ("sim_only_s", "total_wall_s", "peak_rss_mb")})

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(measure, cases))
    write_csv(out/"summary.csv", results)
    write_json(out/"time.json", dict(n_configs=len(cases), total_actual_s=monotonic()-start))
    print(f"Captured-route MoE comparison: {len(results)} cases", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--legacy-moe", required=True, type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    run(args.out.resolve(), args.legacy_moe.resolve(), args.jobs)
