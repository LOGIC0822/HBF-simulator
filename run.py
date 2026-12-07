"""Replay matched LongBench inputs with full Prefill projection coverage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isfinite, prod
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
from time import perf_counter

from worker_identity import ROOT, check_worker, configured_path, results_root

dependency_root = configured_path("V3_DEPENDENCY_ROOT", ROOT.parent)
CHAIN = configured_path("HBF_CHAIN_ROOT", dependency_root / "v3-chain-optimization-20261203")
BUILD = configured_path("HBF_BUILD_DIR", ROOT / "build")
if not (CHAIN / "run.py").is_file() or not (CHAIN / "gpu_simulator/longbench/model_session.py").is_file():
    raise SystemExit(f"v3 replay baseline missing at {CHAIN}. Set HBF_CHAIN_ROOT to the matching v3 baseline.")
sys.path.insert(0, str(CHAIN))
from gpu_simulator.longbench.model_session import CapturedHBMPlan, NativeModel
from gpu_simulator.longbench.model import GEMMS, HW, sm_slots, tile_from_symbol
from gpu_simulator.references import resolve_results_path

# Load the archived benchmark runner under a distinct name to also support
# execution as a module by the local reporting scripts.
spec = spec_from_file_location("archived_replay", CHAIN / "run.py")
archive = module_from_spec(spec)
spec.loader.exec_module(archive)
archive.RESULTS = results_root()
archive.CAPTURE = configured_path("HBF_CAPTURE_DIR", archive.RESULTS / "qwen3-v3-operator-optimization-20261201/config")
archive.PILOT = configured_path("HBF_READ_ACCURACY_ROOT", dependency_root / "v3-read-accuracy-20261203")
archive.VERIFICATION = configured_path("HBF_VERIFICATION_ROOT", dependency_root / "hbf-cosim-v3-latest/verification")
archive.REFERENCE = archive.VERIFICATION / "accuracy-optimization/gpu"


class ProjectionPlan(CapturedHBMPlan):
    def __init__(self, *args, all_prefill_qkv=False, last_layer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_prefill_qkv = all_prefill_qkv
        self.last_layer = last_layer

    def step(self, phase, m, past):
        layout, nodes = super().step(phase, m, past)
        if self.last_layer is not None:
            finish = next(i for i, node in enumerate(nodes)
                          if node["role"] == "down" and node["layer"] == self.last_layer)
            nodes = nodes[:finish+1]
        if phase == "prefill" and self.all_prefill_qkv:
            template, _ = self.template(phase, m, past)
            signatures = {tuple(tuple(n[field]) if isinstance(n[field], list) else n[field]
                                for field in ("symbol", "grid", "block", "registers", "smem"))
                          for n in template["nodes"] if n["role"] == "qkv"}
            if len(signatures) != 1:
                raise ValueError("Full coverage needs one captured QKV layout per Prefill step")
            for node in nodes:
                if node["role"] == "qkv":
                    node.update(modeled_ns=self.entry_ns, read_bytes=0, write_bytes=0, accumulator_read=0)
        return layout, nodes


class SplitKPlan(ProjectionPlan):
    def step(self, phase, m, past):
        layout, nodes = super().step(phase, m, past)
        if phase == "decode" and m == 1:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if (node["role"] != "gate_up" or not node["accumulator_read"] or launch.get("parallel_splits")):
                    continue
                tm, tn, tk, stages = tile_from_symbol(launch["kernel"], node["role"])
                gx, gy, gz = launch["grid"]
                n, k = GEMMS[node["role"]]
                if gy == 1 and n == gx*tn and k % (gz*tk) == 0 and stages > 1:
                    node["memory_replay"] = (0, 1, tm, tn, tk, gx, gy, HW["sms"]*sm_slots(launch), 1, 0, stages-1, 0)
        return layout, nodes


def archived_step_inputs(length):
    steps, source = archive.CASES[length]
    runs = [r for r in archive.jsonl(archive.REFERENCE / source / "requests.jsonl")
            if r["rid"].startswith(f"t{length}-d{steps}-")]
    output, = {tuple(r["output_ids"]) for r in runs}
    prompt = archive.load(archive.VERIFICATION / f"oproj-diagnosis/config/prompt-{length}.json")["tokens"]
    assert len(prompt) == length and len(output) == steps+1 and len(runs) == 5
    yield prompt
    for token in output[:-1]:
        yield [token]


def write_decode_return_profile(output, length, hbm_gbps, roles):
    samples = archive.csv_rows(ROOT / "a100-prefetch/timings.csv")
    by_shape = {}
    for row in samples:
        if row["prefetch_128b"] == "1":
            shape = tuple(int(row[k]) for k in ("n", "k", "tile_n", "tile_k", "splits", "shared", "resident"))
            by_shape.setdefault(shape, []).append(int(row["payload_bytes"])/float(row["kernel_us"])/1000)
    assert len(by_shape) == 3 and all(len(values) == 7 for values in by_shape.values())
    rates = {}
    for node in archive.load(archive.CAPTURE / "captured.json")["decode"][str(length)]["nodes"]:
        role, symbol = node["role"], node["kernel"]
        if role not in roles:
            continue
        n, k = GEMMS[role]
        _, tn, tk, stages = tile_from_symbol(symbol, role)
        gx, gy, gz = node["grid"]
        key = (n, k, tn, tk, gz, node["smem"], sm_slots(node))
        if (key not in by_shape or not symbol.startswith("ampere_bf16_s16816gemm_") or stages != 6
                or gx*tn != n or gy != 1 or prod(node["block"]) != 128):
            raise ValueError(f"No tiled coprocessor read reference for {role}: {key}")
        rate = min(median(by_shape[key]), hbm_gbps)
        assert rates.setdefault(role, rate) == rate
    assert rates.keys() == set(roles)
    output.write_text("".join(f"{role} {rate:.12g}\n" for role, rate in sorted(rates.items())))


def replay(out, mode, length, layer):
    target = "hbf_qkv_replay" if layer is None else "hbf_qkv_prefill_probe"
    if os.getenv("V3_TAG_PROBE"):
        target = "hbf_qkv_tag_probe"
    executable = BUILD / target
    identity = check_worker(executable, CHAIN)
    original = CHAIN / f"runs/wave-weights/{length}/wave-weights"
    config = archive.load(original / "read.json")
    all_qkv = mode in ("coverage", "coverage-profile")
    if all_qkv:
        config["oproj_replay"]["layers"] = list(range(36))
    if mode == "attention-trace":
        template = archive.RESULTS / "qwen3-attention-l2-midshapes-20261201/demand/4096/template.bin"
        config["attention_replay"] = {"trace": {"layers": [1], "files": [str(template)], "local_l1": True}}
    trace = config.get("attention_replay", {}).get("trace")
    if trace is not None:
        trace["files"] = [str(resolve_results_path(path, original)) for path in trace["files"]]
    read = out / "read.json"
    read.write_text(json.dumps(config, indent=2) + "\n")
    plan_type = SplitKPlan if mode == "split-k" else ProjectionPlan
    plan = plan_type(archive.CAPTURE / "captured.json", read_options=read, serve_requests=True,
                     all_prefill_qkv=all_qkv, last_layer=layer)
    (out / "inputs.json").write_text(json.dumps(dict(
        worker=str(executable), worker_sha256=identity["worker_sha256"], chain=str(CHAIN),
        results=str(archive.RESULTS), capture=str(archive.CAPTURE), verification=str(archive.VERIFICATION),
    ), indent=2) + "\n")
    worker = NativeModel(executable, plan, out, max_prefill=length, kv_slots=40961, placement=(),
                         route="hbm", lhb_pages=24576, replica_pages=24576, timeout=7200)
    timings = []
    try:
        start = 0
        engine_start = perf_counter()
        for step, tokens in enumerate(archived_step_inputs(length)):
            past = length + step - 1 if step else 0
            phase = "decode" if step else "prefill"
            finish, pages, count = worker.predict(phase=phase, start_fs=start, past=past, fresh=step == 0,
                                                   slots=[past+1] if step else list(range(1, length+1)),
                                                   request=1, token_ids=tokens)
            assert not pages and finish > start
            timings.append(dict(step=step, phase=phase, sim_ms=(finish-start)/1e12, nodes=count))
            print(mode, length, phase, step, f"{timings[-1]['sim_ms']:.3f} ms", flush=True)
            start = finish
        engine_seconds = perf_counter() - engine_start
        worker.retire(1)
    finally:
        worker.close()
    ledger = archive.csv_rows(out / "model_nodes.csv")
    assert len(ledger) == sum(r["nodes"] for r in timings)
    assert all(int(r["gpu_l2_capacity_bytes"]) == 40 << 20 and int(r["hbf_pages"]) == 0 for r in ledger)
    maximum_layer = 35 if layer is None else layer
    qkv = [r for r in ledger if r["role"] == "qkv" and r["phase"] == "prefill"]
    assert len(qkv) == maximum_layer+1
    if all_qkv:
        assert all(r["qkv_address"] == "1" for r in qkv)
    if mode == "attention-trace":
        assert [(r["layer"], r["role"]) for r in ledger if r.get("attention_trace_used") == "1"] == [
            ("1", "prefill_attention")]
    historical = archive.csv_rows(original / "model_nodes.csv")
    historical_decode = {(r["step"], r["layer"]): r["qkv_address"] for r in historical if r["role"] == "qkv"}
    assert all(r["qkv_address"] == historical_decode[r["step"], r["layer"]] for r in ledger
               if r["phase"] == "decode" and r["role"] == "qkv")
    for record in timings:
        rows = [r for r in ledger if int(r["step"]) == record["step"]]
        gpu_ms = sum(float(r["end_ns"])-float(r["start_ns"]) for r in rows)/1e6
        host_ms = sum(float(r["host_wait_ns"]) for r in rows)/1e6
        assert abs(record["sim_ms"] - gpu_ms - host_ms) < 0.00001
        record.update(node_ms=gpu_ms, host_wait_ms=host_ms,
                      sim_hbm_read_bytes=sum(int(r["hbm_local_read"]) for r in rows),
                      sim_hbm_write_bytes=sum(int(r["hbm_local_write"]) for r in rows))
    override_hbm = os.getenv("V3_HBM_CHANNEL_GROUPS") or os.getenv("V3_HBM_TOPOLOGY")
    archived_l2 = os.getenv("V3_L2_SLICE_MAPPING") == "off" and not os.getenv("V3_GPU_L2_WRITE_BACK")
    if not override_hbm and archived_l2 and mode in ("control", "split-k", "read-profile"):
        assert [r for r in ledger if r["phase"] == "prefill"] == historical[:timings[0]["nodes"]]
        if layer is None and mode == "control":
            assert ledger == historical
    (out / "result.json").write_text(json.dumps(dict(mode=mode, sim_only_s=engine_seconds, steps=timings), indent=2) + "\n")


def launch(output, mode, length, layer, profile_roles, tag_probe, tag_hint, hbm_groups, hbm_topology, l2_write_back,
           slice_settings):
    out = output / str(length) / mode
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("V3_") or k == "V3_DEPENDENCY_ROOT"}
    env.update(V3_CHAIN_REPLAY="stream", V3_CHAIN_ROLES="logits,rope,kv_store,qkv",
               V3_CHAIN_WAVE_WEIGHTS="1", V3_L2_PAGE_LOOKUP_HINT="1")
    if hbm_groups:
        env["V3_HBM_CHANNEL_GROUPS"] = " ".join(hbm_groups)
        (out / "hbm_groups.txt").write_text(env["V3_HBM_CHANNEL_GROUPS"] + "\n")
    if hbm_topology:
        config_file = out / "hbm_topology.txt"
        config_file.write_bytes(hbm_topology.read_bytes())
        env["V3_HBM_TOPOLOGY"] = str(config_file)
    if tag_probe:
        env["V3_TAG_PROBE"] = "1"
    if tag_hint:
        env["V3_L2_TAG_LOOKUP_HINT"] = "1"
    if l2_write_back:
        env["V3_GPU_L2_WRITE_BACK"] = "1"
    if slice_settings:
        env.update(slice_settings)
        (out / "l2_slices.json").write_text(json.dumps(slice_settings, indent=2) + "\n")
    if length == 2048:
        env["V3_ATTENTION_SLOT_PARTITIONS"] = str(archive.PILOT / "runs/attention/first-wave-partitions.txt")
    if mode in ("coverage", "coverage-profile"):
        env["V3_PREFILL_QKV_ALL"] = "1"
    if mode in ("read-profile", "coverage-profile"):
        profile = out / "decode_return_rates.txt"
        prior = CHAIN / f"runs/wave-weights/{length}/wave-weights/read.json"
        write_decode_return_profile(profile, length, archive.load(prior)["ports"]["hbm"]["gbps"], profile_roles)
        env["V3_DECODE_HBM_RETURN_PROFILE"] = str(profile)
    cmd = ["/usr/bin/time", "-f", "%e %M", "-o", str(out / "process.time"), sys.executable, "-B",
           __file__, str(out), "--child", mode, "--length", str(length)]
    if layer is not None:
        cmd += ["--last-layer", str(layer)]
    with (out / "replay.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(length, mode, (out / "process.time").read_text().strip(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", nargs="+", type=int, choices=archive.CASES, required=True)
    modes = ("control", "coverage", "split-k", "read-profile", "coverage-profile", "attention-trace")
    parser.add_argument("--modes", nargs="+", choices=modes, default=("coverage",))
    parser.add_argument("--last-layer", type=int, choices=range(36))
    parser.add_argument("--profile-roles", nargs="+", choices=("gate_up", "down", "oproj"), default=("gate_up", "down"))
    parser.add_argument("--tag-probe", action="store_true")
    parser.add_argument("--tag-hint", action="store_true")
    parser.add_argument("--l2-write-back", action="store_true", help="Store in L2 and send dirty sectors to HBM on eviction")
    slice_mapping = parser.add_mutually_exclusive_group()
    slice_mapping.add_argument("--l2-slices", action="store_true",
                               help="Use the slice tag mapping with a shared return port")
    slice_mapping.add_argument("--no-l2-slices", action="store_true",
                               help="Restore the archived two-partition L2 mapping and shared return")
    parser.add_argument("--l2-slice-merge-ns", type=float, metavar="NS",
                        help="Cross-slice HBM miss merge window in ns")
    parser.add_argument("--l2-slice-return", action="store_true",
                        help="Use independent slice return with an explicit slice mapping")
    hbm = parser.add_mutually_exclusive_group()
    hbm.add_argument("--hbm-groups", nargs=4, metavar=("GROUPS", "STRIPE_B", "RTW_NS", "WTR_NS"),
                     help="Use experimental HBM channel-group queues and turnaround delays")
    hbm.add_argument("--hbm-topology", type=Path, help="Use experimental HBM pseudo-channel queues")
    parser.add_argument("--child", choices=modes, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        length, = args.length
        replay(args.output, args.child, length, args.last_layer)
        return
    if "attention-trace" in args.modes and (args.length != [4096] or args.last_layer != 1):
        parser.error("The 4K attention A/B covers a prefix through layer 1")
    if args.tag_hint and not args.tag_probe:
        parser.error("Use --tag-probe to select the experimental tag lookup worker")
    window = args.l2_slice_merge_ns
    if (window is not None or args.l2_slice_return) and args.no_l2_slices:
        parser.error("Slice timing options require slice mapping")
    if window is not None and (not isfinite(window) or window < 0):
        parser.error("Slice merge window must be finite and nonnegative")
    slice_settings = {}
    if args.l2_slices:
        slice_settings["V3_L2_SLICE_MAPPING"] = "xor"
    elif args.no_l2_slices:
        slice_settings["V3_L2_SLICE_MAPPING"] = "off"
    if window is not None:
        slice_settings["V3_L2_SLICE_MERGE_NS"] = str(window)
    if args.l2_slice_return:
        slice_settings["V3_L2_SLICE_RETURN"] = "1"
    target = ("hbf_qkv_tag_probe" if args.tag_probe else
              "hbf_qkv_prefill_probe" if args.last_layer is not None else "hbf_qkv_replay")
    try:
        check_worker(BUILD / target, CHAIN)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    args.output.mkdir(parents=True)
    jobs = [(mode, length) for mode in args.modes for length in args.length]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        workers = [pool.submit(launch, args.output.resolve(), mode, length, args.last_layer,
                               args.profile_roles, args.tag_probe, args.tag_hint, args.hbm_groups,
                               args.hbm_topology, args.l2_write_back, slice_settings)
                   for mode, length in jobs]
        for worker in workers:
            worker.result()


if __name__ == "__main__":
    main()
