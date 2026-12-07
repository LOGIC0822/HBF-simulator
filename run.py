"""Replay matched LongBench inputs with full Prefill projection coverage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
import json
from math import prod
import os
from pathlib import Path
import re
import subprocess
import sys
from statistics import median
from time import perf_counter


ROOT = Path(__file__).resolve().parent
A100_HBM = ROOT / "configs/a100-pcie-80gb-hbm.txt"
COVERAGE_REPLAY_OPTIONS = {
    "hbm-sector-fill": ("V3_HBM_SECTOR_FILL", "Fill full HBM sectors on cached read misses"),
    "qk-grid-stride": ("V3_QK_GRID_STRIDE", "Keep the captured QK Norm half-warp grid-stride iterations"),
    "rope-fp32-table": ("V3_ROPE_FP32_TABLE", "Use the FP32 table of the captured SGLang fused RoPE"),
    "norm-in-place": ("V3_NORM_IN_PLACE", "Bind fused RMSNorm to its original input and residual buffers"),
    "kv-index-replay": ("V3_KV_INDEX_REPLAY", "Replay the captured Triton token-to-KV-index gather"),
    "elementwise-operands": ("V3_ELEMENTWISE_OPERANDS", "Keep captured SiLU operand tiles and gather dependencies"),
    "input-copy-replay": ("V3_INPUT_COPY_REPLAY", "Replay the captured five-field eager input copy"),
}
dependency_root = ROOT.parent
if not (dependency_root / "v3-chain-optimization-20261203").is_dir():
    dependency_root = Path("/home/ms-admin/workspace1/yiming")
CHAIN = Path(os.environ.get("V3_DEPENDENCY_ROOT", dependency_root)).resolve() / "v3-chain-optimization-20261203"
sys.path.insert(0, str(CHAIN))
from gpu_simulator.longbench.model_session import CapturedHBMPlan, NativeModel
from gpu_simulator.longbench.model import D, FFN, GEMMS, HEADS, HW, KV_HEADS, sm_slots, tile_from_symbol
from gpu_simulator.longbench.run_qkv import DECODE_SYMBOL, qkv_instruction_evidence

# Load the archived benchmark runner under a distinct name to also support
# execution as a module by the local reporting scripts.
spec = spec_from_file_location("archived_replay", CHAIN / "run.py")
archive = module_from_spec(spec)
spec.loader.exec_module(archive)


class ProjectionPlan(CapturedHBMPlan):
    def __init__(self, *args, all_prefill_qkv=False, last_layer=None,
                 qk_grid_stride=False, rope_fp32_table=False, kv_index_replay=False,
                 elementwise_operands=False, norm_in_place=False, input_copy_replay=False,
                 scalar_scan=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_prefill_qkv = all_prefill_qkv
        self.last_layer = last_layer
        self.qk_grid_stride = qk_grid_stride
        self.rope_fp32_table = rope_fp32_table
        self.kv_index_replay = kv_index_replay
        self.elementwise_operands = elementwise_operands
        self.norm_in_place = norm_in_place
        self.input_copy_replay = input_copy_replay
        self.scalar_scan = scalar_scan
        if rope_fp32_table:
            objects = []
            extra = 0
            for name, offset, size, route, tokens in self.objects:
                objects.append((name, offset + extra, size * (2 if name == "rope" else 1), route, tokens))
                if name == "rope":
                    # The existing BF16-sized reservation is page aligned.
                    extra = size
            self.objects = objects
            self.weight_bytes += extra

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
        if self.qk_grid_stride:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if node["role"] != "qknorm":
                    continue
                if (launch["kernel"] != "fused_qknorm_half_warp" or D != 128
                        or launch["grid"][1:] != [1, 1] or launch["block"] != [128, 1, 1]):
                    raise ValueError("QK Norm grid-stride replay requires the captured half-warp kernel")
                # Each 16-lane group processes one head per grid-stride iteration.
                heads_per_iteration = launch["grid"][0] * launch["block"][0] // 16
                node["panels"] = heads_per_iteration
                node["pipeline_groups"] = (m * (HEADS + KV_HEADS) + heads_per_iteration - 1) // heads_per_iteration
        if self.rope_fp32_table:
            template, _ = self.template(phase, m, past)
            if any(launch["role"] == "rope" and launch["kernel"] != "fused_rope_kernel"
                   for launch in template["nodes"]):
                raise ValueError("FP32 rotary table requires the captured SGLang fused RoPE kernel")
        if self.kv_index_replay:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if launch["role"] != "infrastructure_kernel":
                    continue
                # Keep this comparison on the named index generator. Import its buffers
                # without using the older empirical compute estimates for setup kernels.
                node.update(role=launch["role"], modeled_ns=self.entry_ns, read_bytes=0, write_bytes=0)
                if launch["kernel"] == "create_flashinfer_kv_indices_triton":
                    if launch["grid"] != [1, 1, 1]:
                        raise ValueError("KV index replay requires the captured single-request CTA")
                    # Extend builds indices for the cached prefix. New K/V arrives separately.
                    entries = past + m if phase == "decode" else past
                    node.update(role="infrastructure_kernel:create_flashinfer_kv_indices_triton",
                                read_bytes=4*entries, write_bytes=8*entries)
        if self.elementwise_operands:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if node["role"] != "activation":
                    continue
                vector_bytes = 16
                block_bytes = prod(launch["block"]) * vector_bytes
                size = m * FFN * 2
                if launch["kernel"] != "act_and_mul_kernel" or prod(launch["grid"]) * block_bytes != size:
                    raise ValueError("SiLU replay requires the captured dense vectorized launch")
                wave = block_bytes * min(prod(launch["grid"]), HW["sms"] * sm_slots(launch))
                node.update(panels=wave, pipeline_groups=(size+wave-1)//wave)
        if self.norm_in_place:
            template, _ = self.template(phase, m, past)
            for launch in template["nodes"][:len(nodes)]:
                if launch["role"] not in ("norm1", "norm2", "final_norm"):
                    continue
                fused = launch["role"] != "norm1" or launch["layer"] != 0
                if "RMSNormKernel" not in launch["kernel"] or fused != ("FusedAddRMSNorm" in launch["kernel"]):
                    raise ValueError("RMSNorm buffer alias requires the captured fused-add launch")
        if self.input_copy_replay:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if launch["kernel"] != "_small_copy_kernel" or launch["role"] != "infrastructure_kernel":
                    continue
                if launch["grid"] != [5, (m+255)//256, 1]:
                    raise ValueError("Input copy requires the captured five-field CUDA launch")
                size = (3*m+2) * 8
                node.update(role="infrastructure_kernel:_small_copy_kernel", read_bytes=size, write_bytes=size)
        if self.scalar_scan:
            template, _ = self.template(phase, m, past)
            for node, launch in zip(nodes, template["nodes"][:len(nodes)], strict=True):
                if launch["kernel"] == "get_num_kv_splits_triton":
                    if phase != "decode" or m != 1 or launch["grid"] != [1, 1, 1]:
                        raise ValueError("KV split metadata requires the captured single-request Decode launch")
                    node.update(role="infrastructure_kernel:get_num_kv_splits_triton", read_bytes=8, write_bytes=8)
                    continue
                if launch["kernel"] not in ("DeviceScanInitKernel", "DeviceScanKernel"):
                    continue
                if launch["grid"] != [1, 1, 1]:
                    raise ValueError("Scalar CUB scan requires the captured single-tile launch")
                init = launch["kernel"] == "DeviceScanInitKernel"
                if init and "ScanTileStateIlLb1E" not in launch["symbol"]:
                    raise ValueError("Scalar CUB initialization requires the packed int64 tile state")
                if launch["role"] == "infrastructure_kernel":
                    node["role"] = f"infrastructure_kernel:{launch['kernel']}"
                # CUB packs one int64 status and one int64 value per descriptor.
                node.update(read_bytes=0 if init else 8, write_bytes=33*16 if init else 8)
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


def decode_qkv_ldsm_profile(length):
    capture = archive.load(archive.CAPTURE / "captured.json")
    symbols = {node["symbol"] for node in capture["decode"][str(length)]["nodes"] if node["role"] == "qkv"}
    if symbols != {DECODE_SYMBOL}:
        raise ValueError("Decode QKV LDSM accounting requires the captured CUTLASS launch")
    evidence = qkv_instruction_evidence(DECODE_SYMBOL)
    sass = Path(evidence["raw_sass"]).read_text()
    # The backward branch at the end of .L_x_4 closes the K loop.
    # The LDSM sites before that label prepare the first iteration.
    prologue, start, body = sass.partition("\n.L_x_4:\n")
    loop, end, _ = body.partition("\n.L_x_3:\n")
    if not start or not end or not re.search(r"\bBRA `\(\.L_x_4\)", loop):
        raise ValueError("Missing the verified Decode QKV K-loop back edge")
    repeated = len(re.findall(r"\bLDSM\.", loop))
    setup = len(re.findall(r"\bLDSM\.", prologue))
    width_checked = len(re.findall(r"\bLDSM\.16\.M88\.4\b", sass))
    if not repeated or not setup or repeated + setup != evidence["ops"]["LDSM"] or repeated + setup != width_checked:
        raise ValueError("Decode QKV LDSM sites do not match the captured instruction ledger")
    return f"{repeated} {setup}"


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


def replay(out, mode, length, layer, decode_steps=None):
    original = CHAIN / f"runs/wave-weights/{length}/wave-weights"
    config = archive.load(original / "read.json")
    all_qkv = mode in ("coverage", "coverage-profile")
    if all_qkv:
        config["oproj_replay"]["layers"] = list(range(36))
    if mode == "attention-trace":
        template = archive.RESULTS / "qwen3-attention-l2-midshapes-20261201/demand/4096/template.bin"
        config["attention_replay"] = {"trace": {"layers": [1], "files": [str(template)], "local_l1": True}}
    kv_index_replay = bool(os.getenv("V3_KV_INDEX_REPLAY"))
    if kv_index_replay:
        config["metadata_replay"] = True
    read = out / "read.json"
    read.write_text(json.dumps(config, indent=2) + "\n")
    plan_type = SplitKPlan if mode == "split-k" else ProjectionPlan
    plan = plan_type(archive.CAPTURE / "captured.json", read_options=read, serve_requests=True,
                     all_prefill_qkv=all_qkv, last_layer=layer,
                     qk_grid_stride=bool(os.getenv("V3_QK_GRID_STRIDE")),
                     rope_fp32_table=bool(os.getenv("V3_ROPE_FP32_TABLE")), kv_index_replay=kv_index_replay,
                     elementwise_operands=bool(os.getenv("V3_ELEMENTWISE_OPERANDS")),
                     norm_in_place=bool(os.getenv("V3_NORM_IN_PLACE")),
                     input_copy_replay=bool(os.getenv("V3_INPUT_COPY_REPLAY")),
                     scalar_scan=bool(os.getenv("V3_SCALAR_SCAN")))
    target = "hbf_qkv_replay" if layer is None else "hbf_qkv_prefill_probe"
    if os.getenv("V3_TAG_PROBE"):
        target = "hbf_qkv_tag_probe"
    executable = ROOT / "build" / target
    worker = NativeModel(executable, plan, out, max_prefill=length, kv_slots=40961, placement=(),
                         route="hbm", lhb_pages=24576, replica_pages=24576, timeout=7200)
    timings = []
    try:
        start = 0
        engine_start = perf_counter()
        inputs = archived_step_inputs(length)
        if decode_steps is not None:
            inputs = islice(inputs, decode_steps + 1)
        for step, tokens in enumerate(inputs):
            past = length + step - 1 if step else 0
            phase = "decode" if step else "prefill"
            step_start = perf_counter()
            finish, pages, count = worker.predict(phase=phase, start_fs=start, past=past, fresh=step == 0,
                                                   slots=[past+1] if step else list(range(1, length+1)),
                                                   request=1, token_ids=tokens)
            assert not pages and finish > start
            timings.append(dict(step=step, phase=phase, sim_ms=(finish-start)/1e12, nodes=count,
                                sim_wall_s=perf_counter()-step_start))
            print(mode, length, phase, step, f"{timings[-1]['sim_ms']:.3f} ms simulated, "
                  f"{timings[-1]['sim_wall_s']:.2f} s wall", flush=True)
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
    variant = (override_hbm or not os.getenv("V3_GPU_L2_WRITE_THROUGH") or
               os.getenv("V3_L2_SLICE_MAPPING") != "off" or
               not (os.getenv("V3_LEGACY_HBM_GPU_RETURN") or os.getenv("V3_DECODE_HBM_RETURN_PROFILE"))
               or os.getenv("V3_FFN_WEIGHT_TAGS")
               or os.getenv("V3_HBM_SECTOR_FILL")
               or os.getenv("V3_QK_GRID_STRIDE") or os.getenv("V3_ROPE_FP32_TABLE")
               or os.getenv("V3_NORM_IN_PLACE") or kv_index_replay or os.getenv("V3_ELEMENTWISE_OPERANDS")
               or os.getenv("V3_INPUT_COPY_REPLAY") or os.getenv("V3_SCALAR_SCAN"))
    if not variant and mode in ("control", "split-k", "read-profile"):
        assert [r for r in ledger if r["phase"] == "prefill"] == historical[:timings[0]["nodes"]]
        if layer is None and mode == "control" and decode_steps is None:
            assert ledger == historical
    (out / "result.json").write_text(json.dumps(dict(mode=mode, sim_only_s=engine_seconds, steps=timings), indent=2) + "\n")


def launch(output, mode, length, layer, profile_roles, tag_probe, tag_hint, hbm_groups, hbm_topology, l2_write_back,
           replay_options, scalar_scan, ffn_weight_tags, write_through, no_l2_slices, legacy_hbm_gpu_return,
           shared_hbm, decode_steps=None, loop_ldsm=False):
    out = output / str(length) / mode
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("V3_") or k in ("V3_DEPENDENCY_ROOT", "V3_QKV_PANEL_TRACE",
                                               "V3_OVERLAP_SPLIT_EPILOGUE")}
    env.update(V3_CHAIN_REPLAY="stream", V3_CHAIN_ROLES="logits,rope,kv_store,qkv",
               V3_CHAIN_WAVE_WEIGHTS="1", V3_L2_PAGE_LOOKUP_HINT="1")
    if loop_ldsm:
        env["V3_DECODE_QKV_LDSM_PROFILE"] = decode_qkv_ldsm_profile(length)
    if mode == "coverage" and not (hbm_groups or hbm_topology or shared_hbm):
        hbm_topology = A100_HBM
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
    if write_through:
        env["V3_GPU_L2_WRITE_THROUGH"] = "1"
    if no_l2_slices:
        env["V3_L2_SLICE_MAPPING"] = "off"
    if legacy_hbm_gpu_return:
        env["V3_LEGACY_HBM_GPU_RETURN"] = "1"
    if ffn_weight_tags:
        env["V3_FFN_WEIGHT_TAGS"] = "1"
    for option, (variable, _) in COVERAGE_REPLAY_OPTIONS.items():
        enabled = replay_options[option]
        if enabled is None:
            enabled = mode == "coverage"
        if enabled:
            env[variable] = "1"
    if scalar_scan:
        env["V3_SCALAR_SCAN"] = "1"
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
    if decode_steps is not None:
        cmd += ["--decode-steps", str(decode_steps)]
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
    parser.add_argument("--decode-steps", type=int, help="Replay only this many archived Decode steps after Prefill")
    parser.add_argument("--decode-qkv-loop-ldsm", action="store_true",
                        help="Count captured QKV loop and prologue LDSM instructions separately")
    parser.add_argument("--profile-roles", nargs="+", choices=("gate_up", "down", "oproj"), default=("gate_up", "down"))
    parser.add_argument("--tag-probe", action="store_true")
    parser.add_argument("--tag-hint", action="store_true")
    write = parser.add_mutually_exclusive_group()
    write.add_argument("--l2-write-back", action="store_true", help="Explicitly select the default L2 writeback policy")
    write.add_argument("--l2-write-through", action="store_true", help="Use the historical HBM-first GPU store model")
    parser.add_argument("--no-l2-slices", action="store_true", help="Use the historical partition-wide L2 return model")
    parser.add_argument("--legacy-hbm-gpu-return", action="store_true", help="Charge the historical HBM-to-GPU return port")
    parser.add_argument("--ffn-weight-tags", action="store_true", help="Replay FFN weight tags without changing the GPU write policy")
    for option, (_, description) in COVERAGE_REPLAY_OPTIONS.items():
        parser.add_argument(f"--{option}", action=argparse.BooleanOptionalAction,
                            help=f"{description} (enabled by default in coverage)")
    parser.add_argument("--scalar-scan", action="store_true", help="Replay the captured CUB single-tile int64 scan storage")
    hbm = parser.add_mutually_exclusive_group()
    hbm.add_argument("--hbm-groups", nargs=4, metavar=("GROUPS", "STRIPE_B", "RTW_NS", "WTR_NS"),
                     help="Use experimental HBM channel-group queues and turnaround delays")
    hbm.add_argument("--hbm-topology", type=Path, help="Use experimental HBM pseudo-channel queues")
    hbm.add_argument("--shared-hbm", action="store_true", help="Use the historical shared HBM service")
    parser.add_argument("--child", choices=modes, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.decode_steps is not None and not 0 <= args.decode_steps <= min(archive.CASES[n][0] for n in args.length):
        parser.error("--decode-steps must be between zero and the available captured steps for each input")
    if args.child:
        length, = args.length
        replay(args.output, args.child, length, args.last_layer, args.decode_steps)
        return
    if "attention-trace" in args.modes and (args.length != [4096] or args.last_layer != 1):
        parser.error("The 4K attention A/B covers a prefix through layer 1")
    if args.tag_hint and not args.tag_probe:
        parser.error("Use --tag-probe to select the experimental tag lookup worker")
    args.output.mkdir(parents=True)
    jobs = [(mode, length) for mode in args.modes for length in args.length]
    replay_options = {option: getattr(args, option.replace("-", "_")) for option in COVERAGE_REPLAY_OPTIONS}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        workers = [pool.submit(launch, args.output.resolve(), mode, length, args.last_layer,
                               args.profile_roles, args.tag_probe, args.tag_hint, args.hbm_groups,
                               args.hbm_topology, args.l2_write_back, replay_options, args.scalar_scan, args.ffn_weight_tags,
                               args.l2_write_through, args.no_l2_slices, args.legacy_hbm_gpu_return, args.shared_hbm,
                               args.decode_steps, args.decode_qkv_loop_ldsm)
                   for mode, length in jobs]
        for worker in workers:
            worker.result()


if __name__ == "__main__":
    main()
