"""Build and check the existing simulator and re-run the exact read calibration."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
from time import monotonic

from common import BUILD, ROOT, execute, read_csv, write_csv, write_json

BUILD_TARGETS = {
    "--scenario": "hbf_scenario_replay",
    "--read-probe": "hbf_read_probe",
    "": "hbf_qkv_replay",
    "--probe": "hbf_qkv_prefill_probe",
    "--tag-probe": "hbf_qkv_tag_probe",
    "--test-l2": "test_l2_storage",
    "--test-hbm-topology": "test_hbm_topology",
    "--test-hbm-groups": "test_hbm_channel_groups",
    "--test-writeback": "test_hbf_writeback_sdk",
    "--writeback": "hbf_kv_save_benchmark",
    "--test-read-coalescing": "test_read_coalescing",
}
TOPOLOGY = ("solo", "same", "peer", "independent", "fairness", "multi", "map", "page-map",
            "credits", "write-data-completion")
COALESCING = ("contiguous", "cap-4", "sparse", "objects", "unaligned", "boundary", "tail",
              "cold-contiguous", "cold-spaced", "cold-disabled", "mixed-sram", "mixed-hbm")


def run(out, prior):
    out.mkdir(parents=True)
    source = [*ROOT.glob("src/**/*.cpp"), *ROOT.glob("src/**/*.hpp"),
              *ROOT.glob("tests/*.cpp"), *ROOT.glob("scenarios/*.cpp"), ROOT / "build.sh"]
    chain = Path(os.environ["HBF_ARCHIVED_CHAIN"])
    runtime = out / "runtime-chain"
    env = dict(HBF_CHAIN_ROOT=str(runtime), HBF_BUILD_DIR=str(BUILD))
    execute(out / "prepare", ["bash", "prepare_v3.sh", chain, runtime], env=env,
            inputs=[ROOT / "prepare_v3.sh", ROOT / "v3-runtime.patch"])

    def build(item):
        flag, binary = item
        execute(out / "build" / binary, ["bash", "build.sh", *([flag] if flag else [])],
                env=env, timeout=300, inputs=source, outputs=[BUILD / binary])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(build, BUILD_TARGETS.items()))

    tests = [("test_l2_storage", ()), ("test_hbm_channel_groups", ())]
    tests += [("test_hbm_topology", (mode,)) for mode in TOPOLOGY]
    tests += [("test_read_coalescing", (mode,)) for mode in COALESCING]
    tests += [("test_hbf_writeback_sdk", (medium, *([ctl] if ctl else [])))
              for medium, ctl in itertools.product(("sram", "hbm"), ("", "grouped", "topology"))]
    started = monotonic()
    for binary, args in tests:
        execute(out / "tests" / "-".join((binary, *args)), [BUILD / binary, *args], inputs=[BUILD / binary])
    text = f"Unit tests: {len(tests)} passed, 0 failed, {monotonic() - started:.2f} s"
    print(text, flush=True)
    (out / "unit_summary.txt").write_text(text + "\n")
    execute(out / "stock-smoke", ["bash", "run_v3.sh", "replay", out / "stock-smoke/replay",
                                    "--length", "2048", "--modes", "coverage-profile", "--last-layer", "0"],
            env=env, timeout=480,
            inputs=[ROOT / "run_v3.sh", BUILD / "hbf_qkv_replay", BUILD / "hbf_qkv_prefill_probe"])

    configs = [("prepare", 128, qd, count, bw, "padded", 128)
               for qd, count, bw in itertools.product((64, 128), (512, 8192), (1766, 883))]
    configs += [("direct", 4, 128, 4096, 1766, "gap", cap) for cap in (4, 128)]

    def probe(config):
        route, kib, qd, count, bw, layout, cap = config
        argv = [BUILD / "hbf_read_probe", route, kib, qd, count, bw, layout, 0, "-", cap]
        folder = out / "calibration" / "-".join(map(str, config))
        execute(folder, argv, inputs=[BUILD / "hbf_read_probe"])
        row, = read_csv(folder / "stdout.log")
        row.update(source="sim", window_mib=count * kib / 1024, cap_kib=cap,
                   device_gbps=int(row["sdk_bytes"]) * 1e6 / int(row["device_finish_fs"]),
                   read_amp=int(row["sdk_bytes"]) / int(row["useful_bytes"]))
        row["hbm_gbps_effective"] = (int(row["useful_bytes"]) * 1e6 / int(row["hbm_ready_fs"])
                                    if int(row["hbm_ready_fs"]) else None)
        print("read calibration", route, kib, qd, count, bw, layout, cap,
              f"device={row['device_gbps']:.6f}", f"hbm={row['hbm_gbps_effective']}",
              "read_amp=" + str(row["read_amp"]), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(probe, configs))
    write_csv(out / "calibration.csv", rows)
    former = read_csv(prior)
    checked = []
    for row in rows:
        if row["mode"] != "prepare":
            if row["read_amp"] != 1 or row["sdk_pages"] != row["sdk_transactions"]:
                raise RuntimeError("Sparse 4 KiB page accounting changed")
            continue
        reference = next(old for old in former if old["route"] == "prepare"
                         and old["layout"] == "padded" and old["request_kib"] == "128"
                         and float(old["window_mib"]) == row["window_mib"]
                         and old["qd"] == row["app_qd"] and old["hbm_rated_gbps"] == row["hbm_gbps"])
        for field in ("device_gbps", "hbm_gbps_effective"):
            if abs(float(reference["after_" + field]) - row[field]) > 1e-6:
                raise RuntimeError(f"Regression against prior read calibration: {field}: {row}")
        bw = int(row["hbm_gbps"])
        threshold = 0.9 * min(bw, 1536)
        assert min(row["device_gbps"], row["hbm_gbps_effective"]) >= threshold, row
        checked.append(dict(window_mib=row["window_mib"], hbm_gbps=bw, threshold=threshold,
                            qd=int(row["app_qd"])))
    sparse = [row for row in rows if row["mode"] == "direct"]
    for key in ("sdk_pages", "sdk_transactions", "sdk_bytes", "device_finish_fs", "consumer_finish_fs"):
        assert sparse[0][key] == sparse[1][key], key
    write_json(out / "gate.json", {"decision": "PASS", "checks": checked, "unit_tests": len(tests),
                                 "sparse_read_amp": 1, "stock_smoke": True})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior-calibration", required=True, type=Path)
    args = parser.parse_args()
    run(args.out.resolve(), args.prior_calibration.resolve())
