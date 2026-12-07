"""Replay the archived shared-prefix, session restore and block-sparse read plans."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import time

from common import digest, read_csv, write_csv, write_json
from moe import quantiles
from replay import FS_PER_MS, PAGE, Plan

SCENARIOS = ("shared-prefix-kv", "session-kv-cache", "block-sparse-kv-cache")


def archived_plan(path, setup):
    raw = path.read_text().splitlines()
    tier, mapped, cap, local, reserved, replica, lhb, *_ = raw[0].split()
    hbf = tier in ("direct", "staged")
    original = setup == "legacy_ports" or tier in ("ddr", "ssd")
    hbm = int(raw[1].split()[0])
    if setup == "half":
        assert hbf
        cap, hbm = 40_000_000_000, 883
    job_line = 13 if tier in ("ddr", "ssd") else 7
    job_count = int(raw[job_line])
    plan = Plan(tier, int(mapped), int(local), int(reserved), int(replica), int(lhb),
                hbm_capacity=int(cap), hbm_gbps=hbm, max_kib=4 if original else 128,
                legacy_ports=original)
    remote_window = False
    for line in raw[job_line+1:]:
        op, *fields = line.split()
        if op not in ("L", "R", "B", "C"):
            raise ValueError(f"Unsupported operation {op} in read-only archive {path}")
        plan.jobs.append((op, *map(int, fields)))
        if op == "R":
            payload = list(map(int, fields))
            spans = payload[payload[1]+3:]
            remote_window |= any(size >= 128 * 1024 for size in spans[1::2])
    assert len(plan.jobs) == job_count
    plan.stream_remote = hbf and remote_window and not original
    return plan


def compare(out, scenario, old, folder, setup):
    plan_path = folder / "native_plan.txt"
    sample_path = folder / "comparison.csv"
    plan = archived_plan(plan_path, setup)
    jobs, counters, record = plan.run(out / scenario / old["case"] / setup)
    archived = read_csv(sample_path)
    hbf = plan.tier in ("direct", "staged")
    row = dict(scenario=scenario, case=old["case"], tier=plan.tier, setup=setup,
               source="sim", compute_source="analytical" if scenario != "shared-prefix-kv" else None,
               hardware=("hbm_replace_hbf" if setup == "half" else "hbm_plus_hbf") if hbf else
               ("pure_hbm" if plan.tier == "hbm" else plan.tier),
               read_plan_sha256=digest(plan_path), sample_labels_sha256=digest(sample_path),
               request_count=len(archived), remote_bytes=counters["hbf_bytes"],
               sdk_requests=counters["sdk_requests"] if hbf else 0,
               sim_only_s=record["sim_only_s"], total_wall_s=record["total_wall_s"],
               peak_rss_mb=record["peak_rss_mb"], completion_ms=counters["ready_fs"] / FS_PER_MS,
               old_completion_ms=float(old["simulated_makespan_ms"]))
    case_dir = out / scenario / old["case"] / setup
    samples = []
    for anchor in archived:
        begin = jobs[int(anchor.get("io_begin") or anchor["io"])]["start_fs"]
        load_end = jobs[int(anchor["io"])]["ready_fs"]
        stop = jobs[int(anchor["response"])]["ready_fs"]
        arrival = jobs[int(anchor["arrival_dependency"])]["ready_fs"] if anchor.get("arrival_dependency") else begin
        samples.append(dict(request_id=int(anchor["request_id"]),
                            hbm_hit=int(anchor["hbm_hit"]) if "hbm_hit" in anchor else None,
                            io_ms=(load_end-begin) / FS_PER_MS, response_ms=(stop-arrival)/FS_PER_MS,
                            useful_bytes=int(anchor.get("effective_bytes", 0)),
                            begin_fs=begin, io_end_fs=load_end, end_fs=stop))
    row["total_rps"] = len(archived) * 1000 / row["completion_ms"]
    row["sla_ms"] = 1000 if scenario == "shared-prefix-kv" else 200 if scenario == "session-kv-cache" else 50
    if scenario == "shared-prefix-kv":
        row.update(prefix_sharing=old["prefix_sharing"], cold_supply_ms=samples[0]["io_ms"],
                   second_supply_ms=samples[1]["io_ms"], old_cold_supply_ms=float(old["cold_supply_ms"]),
                   old_second_supply_ms=float(old["second_supply_ms"]),
                   old_second_device_bytes=int(old["second_device_bytes"]),
                   **quantiles([r["io_ms"] for r in samples], "supply"))
        row["sla_pass"] = None  # The archived graph covers prefix supply, not TTFT.
        row["prefix_tokens_per_second"] = row["total_rps"] * int(old["prefix_tokens"])
    elif scenario == "session-kv-cache":
        reload = [r["io_ms"] for r in samples if not r["hbm_hit"]]
        resume = [r["response_ms"] for r in samples]
        row.update(overcommit=int(old["overcommit"]), **quantiles(reload, "reload"),
                   **quantiles(resume, "resume"),
                   old_reload_p95_ms=float(old["reload_ms_p95"]),
                   old_resume_p95_ms=float(old["first_token_ms_p95"]),
                   effective_read_gbps=row["remote_bytes"] / sum(reload) / 1e6 if row["remote_bytes"] else None)
        row["sla_pass"] = row["resume_p95_ms"] <= row["sla_ms"]
    else:
        step = [r["response_ms"] for r in samples]
        useful = sum(r["useful_bytes"] for r in samples)
        row.update(policy=old["policy"], block_bytes=old["block_bytes"],
                   access_percent=old["access_percent"], locality=old["locality"], layout=old["layout"],
                   effective_kv_bytes=useful, read_amp=row["remote_bytes"] / useful,
                   old_read_amp=float(old["read_amplification"]),
                   old_tpot_p95_ms=float(old["tpot_ms_p95"]), **quantiles(step, "tpot"))
        row["sla_pass"] = row["tpot_p95_ms"] <= row["sla_ms"]
    assert counters["sdk_failures"] == 0 and row["remote_bytes"] == counters["hbf_pages"] * PAGE
    write_csv(case_dir / "samples.csv", samples)
    write_json(case_dir / "case_summary.json", row)
    return row


def run(out, archive, workers):
    start = time.monotonic()
    out.mkdir(parents=True)
    cases = []
    for scenario in SCENARIOS:
        prefix = archive / scenario
        for old in read_csv(prefix / "comparison.csv"):
            path = prefix / "cases" / old["case"]
            cases.append((scenario, old, path, "full"))
            if old["tier"] in ("staged", "direct"):
                cases.append((scenario, old, path, "half"))
                if scenario != "block-sparse-kv-cache" or old["policy"] == "full":
                    cases.append((scenario, old, path, "legacy_ports"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda case: compare(out, *case), cases))
    assert {row["scenario"] for row in results} == set(SCENARIOS)
    write_csv(out / "summary.csv", results)
    write_json(out / "time.json", dict(total_actual_s=time.monotonic()-start, n_configs=len(results)))
    print(f"KV archive replays: {len(results)} cases from {len(SCENARIOS)} scenarios", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--legacy-results", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.out.resolve(), args.legacy_results.resolve(), args.jobs)
