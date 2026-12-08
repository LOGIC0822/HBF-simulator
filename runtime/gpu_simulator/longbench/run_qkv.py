"""Generate address events for a captured Qwen3 BF16 Prefill QKV kernel."""
import argparse
import csv
import hashlib
from collections import defaultdict
from functools import lru_cache
from io import StringIO
from math import ceil
from pathlib import Path
import sqlite3
import subprocess

from elftools.elf.elffile import ELFFile

from ..references import BENCHMARK, NATIVE, RESULTS, SDK, SYSTEMC, load, resolve_results_path, save, save_csv
from .model import GEMMS, HW, sm_slots, tile_from_symbol


ARCHIVE = RESULTS / "qwen3-longbench-whitebox-20261127"
A100_PCIE_L2_BYTES = 40 * 1024**2
PREFILL_SYMBOL = "ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn"
PREFILL_WIDE_N_SYMBOL = "ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn"
SPLIT_SYMBOL = "ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn"
DECODE_SYMBOL = (
    "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE"
)


def prefill_qkv_dispatch(node, tokens, tm, *, include_long=False):
    """Return the effective CTA order calibrated on A100 Prefill QKV."""
    if (node["symbol"] not in (PREFILL_SYMBOL, PREFILL_WIDE_N_SYMBOL)
            or not 1024 <= tokens <= (40960 if include_long else 8192) or node["grid"][2] != 1
            or sm_slots(node) != 1):
        return ()
    gx, gy, _ = node["grid"]
    # Each group covers up to 1024 activation rows. Adjacent launches in the
    # group reuse the same weight tile before advancing to the next N tile.
    m_tiles = 1024 // tm
    return tuple(y*gx + x
                 for first in range(0, gy, m_tiles)
                 for x in range(gx)
                 for y in range(first, min(first + m_tiles, gy)))


def dispatch_wire(order):
    return " ".join(map(str, (len(order), *order))) + "\n"


@lru_cache(maxsize=16)
def qkv_instruction_evidence(symbol):
    spec = load(ARCHIVE / "ir/instruction_index.json")[symbol]
    module = resolve_results_path(spec["module"], ARCHIVE)
    with module.open("rb") as elf:
        text = ELFFile(elf).get_section_by_name(".text." + symbol).data()
    if hashlib.sha256(text).hexdigest() != spec["text_sha256"]:
        raise ValueError("Captured QKV machine code changed")
    sass = resolve_results_path(spec["raw_sass"], ARCHIVE)
    instructions = sass.read_text()
    for mnemonic in ("SR_CTAID.X", "SR_CTAID.Y", "SR_CTAID.Z", "LDGSTS", "LDGDEPBAR", "DEPBAR.LE", "HMMA", "STG"):
        if mnemonic not in instructions:
            raise ValueError(f"Missing expected QKV instruction {mnemonic}")
    return spec


def captured_qkv(tokens, symbol):
    launches = load(BENCHMARK / "ir/dense_launches.json")
    entries = [row for row in launches.get(f"{tokens}:qkv", ()) if row["role"] == "qkv"]
    if len(entries) != 1 or entries[0]["symbol"] != symbol:
        raise ValueError(f"No supported captured QKV dispatch for M={tokens}")
    node = entries[0]
    n, k = GEMMS["qkv"]
    tm, tn, tk, stages = tile_from_symbol(node["kernel"], "qkv")
    x, y, z = node["grid"]
    if symbol == DECODE_SYMBOL and tokens == 1 and (x, y, z) == (8, 12, 1):
        # CUTLASS folds low bits of blockIdx.x into the output-column tile.
        x, y = x*y, 1
    if x != ceil(n / tn) or y != ceil(tokens / tm):
        raise ValueError("Captured QKV grid is inconsistent with the tile and matrix sizes")
    spec = qkv_instruction_evidence(symbol)
    module = resolve_results_path(spec["module"], ARCHIVE)
    sass = resolve_results_path(spec["raw_sass"], ARCHIVE)

    return {
        "m": tokens, "n": n, "k": k, "tile": [tm, tn, tk], "stages": stages,
        "launch": node, "logical_grid": [x, y, z], "text_sha256": spec["text_sha256"], "cubin": str(module),
        "sass": str(sass), "opcodes": spec["ops"],
        "cta_dispatch_order": prefill_qkv_dispatch(node, tokens, tm),
        "l2_packet_rows": 16,
        "layout": {"A": [tokens, k], "B": [n, k], "C": [tokens, n]},
        "assumptions": [
            "Row-major BF16 logical tensors from the captured torch linear shape",
            "CTA order uses the A100 Prefill locality model when supplied, or X-fast order otherwise",
            "One CTA per SM for the timed kernel, partitioned sector LRU and local write-through C",
            "Warm case preloads weights in x-then-K order and obeys modeled L2 capacity",
            "Split-K inspection assumes equally partitioned Tile K iterations; the runtime partition argument and semaphore timing remain to be verified",
        ],
    }


def header(case):
    m, n, k = (case[key] for key in ("m", "n", "k"))
    return " ".join(map(str, (m, n, k, *case["tile"], case["stages"], *case["logical_grid"]))) + "\n"


def run(binary, arguments, input_text):
    process = subprocess.run(
        [str(binary), *arguments], input=input_text,
        stdout=subprocess.PIPE, check=True, text=True,
    )
    rows = list(csv.DictReader(StringIO(process.stdout)))
    if not rows:
        raise ValueError("QKV worker produced an empty result")
    return rows


def validate_addresses(case, rows):
    """Check packet coverage against the 16-byte lanes in the archived LDGSTS prologue."""
    m, n, k = (case[key] for key in ("m", "n", "k"))
    tm, tn, tk = case["tile"]
    samples = defaultdict(set)
    for row in rows:
        x, y, z, panel = (int(row[key]) for key in ("tile_x", "tile_y", "split_z", "k_panel"))
        key = x, y, z, panel, row["tensor"]
        offset, count, width, stride = (int(row[key]) for key in ("offset", "rows", "bytes_per_row", "stride"))
        for r in range(count):
            lines = {(offset + r*stride + pos) for pos in range(0, width, 16)}
            if samples[key].intersection(lines):
                raise ValueError(f"Overlapping address packets for {key}")
            samples[key].update(lines)

    for (x, y, z, panel, tensor), actual in samples.items():
        if tensor == "C":
            expected = {
                2*(r*n + col) for r in range(y*tm, min(m, (y+1)*tm))
                for col in range(x*tn, min(n, (x+1)*tn), 8)
            }
        else:
            tile_rows, tile_id, bound = (tm, y, m) if tensor == "A" else (tn, x, n)
            # A 128 B row interval is covered by eight 16 B lane vectors.
            threads = case["launch"]["block"][0]
            rows_per_site = threads // 8
            expected = set()
            for block in range(tile_rows // rows_per_site):
                for lane in range(threads):
                    r = tile_id*tile_rows + rows_per_site*block + lane//8
                    col = panel*tk + (lane % 8)*8
                    if r < bound and col < k:
                        expected.add(2*(r*k + col))
        if actual != expected:
            raise ValueError(f"Incorrect byte coverage for tile {(x, y, z)}, K panel {panel}, {tensor}")
    return len(samples)


def archived_kernel_ns(case):
    """Read measured time only after completing the prediction."""
    uri = (ARCHIVE / "raw/dense.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        durations = connection.execute(
            """SELECT k.end-k.start
               FROM NVTX_EVENTS n
               JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.start>=n.start AND r.start<n.end
               JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
               JOIN StringIds s ON k.mangledName=s.id
               WHERE n.text=? AND s.value=? AND k.gridX=? AND k.gridY=? AND k.gridZ=?""",
            (f"SHAPE|{case['m']}|qkv", case["launch"]["symbol"], *case["launch"]["grid"]),
        ).fetchall()
    if len(durations) != 1:
        raise ValueError("Expected one matching isolated QKV kernel measurement")
    return durations[0][0]


def hardware_line(case):
    params = (
        HW["sms"], case["launch"]["block"][0], case["opcodes"]["HMMA"], case["opcodes"]["LDSM"],
        A100_PCIE_L2_BYTES,
        HW["sm_mhz"], HW["tensor_flops"], HW["shared_bw"],
        HW["warp_issue"], HW["barrier_threads"], HW["l2_lookup_ns"], HW["l2_bw"],
        HW["hbm_extra_ns"], HW["hbm_bw"],
    )
    return " ".join(map(str, params)) + "\n"


def build_worker(output, sdk, systemc):
    build = output / "build"
    source = Path(__file__).with_name("qkv_replay.cpp")
    subprocess.run([
        "cmake", "-S", str(NATIVE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
        f"-DHBF_SDK_ROOT={sdk.resolve()}", f"-DSYSTEMC_ROOT={systemc.resolve()}",
        f"-DHBF_QKV_REPLAY_SOURCE={source}",
    ], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "hbf_qkv_replay", "-j", "2"], check=True)
    return build / "hbf_qkv_replay"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=431)
    parser.add_argument("--routes", nargs="+", choices=("hbm", "staged", "direct"),
                        default=("hbm", "staged", "direct"))
    parser.add_argument("--cache", nargs="+", choices=("cold", "warm"), default=("cold", "warm"))
    parser.add_argument("--device-credits", type=int, default=32)
    parser.add_argument("--replica-pages", type=int, default=12288)
    parser.add_argument("--sdk-root", type=Path, default=SDK)
    parser.add_argument("--systemc-root", type=Path, default=SYSTEMC)
    args = parser.parse_args()
    if args.device_credits <= 0 or args.replica_pages <= 0:
        parser.error("Page capacity and credits must be positive")
    if len(set(args.routes)) != len(args.routes) or len(set(args.cache)) != len(args.cache):
        parser.error("Routes and cache states must be unique")
    if not (args.systemc_root / "include/systemc").is_file():
        parser.error("--systemc-root must point to the SDK-compatible SystemC installation")
    case = captured_qkv(args.tokens, PREFILL_SYMBOL)
    split = captured_qkv(70, SPLIT_SYMBOL)
    if sm_slots(case["launch"]) != 1 or case["launch"]["grid"][2] != 1:
        parser.error("The timed QKV template requires one CTA per SM and the nonsplit kernel")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = build_worker(output, args.sdk_root, args.systemc_root)
    save(output / "inputs.json", {
        "timed_case": case, "split_address_inspection": split, "hardware_from_longbench": HW,
        "routes": args.routes, "cache_states": args.cache,
        "device_credits": args.device_credits, "replica_pages": args.replica_pages,
        "sdk_root": str(args.sdk_root.resolve()), "systemc_root": str(args.systemc_root.resolve()),
    })
    ordinary = run(binary, ("inspect",), header(case))
    split_samples = run(binary, ("inspect",), header(split))
    save_csv(output / "addresses.csv", ordinary)
    save_csv(output / "split_addresses.csv", split_samples)
    save(output / "address_validation.json", {
        "nonsplit_tensor_samples": validate_addresses(case, ordinary),
        "conditional_split_tensor_samples": validate_addresses(split, split_samples),
        "granularity_bytes": 16,
    })
    order = case["cta_dispatch_order"]
    input_text = header(case) + hardware_line(case) + (dispatch_wire(order) if order else "")
    predictions = []
    for route in args.routes:
        for cache in args.cache:
            predictions.extend(run(binary, (
                route, cache, str(args.device_credits), str(args.replica_pages),
                str(output / f"{route}_{cache}_events.csv"),
            ) + (("dispatch",) if order else ()), input_text))
    save_csv(output / "predictions.csv", predictions)
    measured = archived_kernel_ns(case)
    save(output / "archived_comparison.json", {
        "archived_isolated_qkv_kernel_ns": measured,
        "cache_preparation_of_capture": "unspecified",
        "simulated_hbm_kernel_ns": {r["cache"]: float(r["kernel_us"])*1000
                                   for r in predictions if r["route"] == "hbm"},
        "hardware_address_trace_and_matched_traffic_counters": "unavailable in the capture",
    })


if __name__ == "__main__":
    main()
