"""Build full Qwen3-8B forward steps and drive a persistent Hybrid worker."""
import argparse
from bisect import bisect_left, bisect_right
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import select
import subprocess

from ..references import BENCHMARK, SDK, SYSTEMC, load, save, save_csv
from .attention import replay_cta, stage1_instruction_path, stage2_instruction_path
from .model import D, GEMMS, HEADS, HIDDEN, KV_HEADS, VOCAB, attention, critical, dense, elementwise, rolling, tile_from_symbol
from .prefill_attention import PrefillAttention
from .read_options import ReadOptions
from .run_layer import HW, estimate, forward_nodes
from .run_qkv import (
    DECODE_SYMBOL, build_worker, captured_qkv, dispatch_wire, hardware_line, header,
    prefill_qkv_dispatch, qkv_instruction_evidence, sm_slots,
)


LAYERS = 36
FS_PER_SECOND = 10**15
ELEMENT_BYTES = 2
DEFAULT_HBM_BYTES = 80_000_000_000
FS_PER_NS = 10**6
CONTEXT_LIMIT = 40960
PAGE_BYTES = 4096


def local_weights():
    regions = {}
    end = 0
    # Qwen3-8B keeps independent embedding and LM head weights in BF16.
    for layer, role, elements in [
        (layer, role, math.prod(GEMMS[role]))
        for layer in range(LAYERS) for role in ("oproj", "gate_up", "down")
    ] + [(None, role, math.prod(GEMMS["logits"])) for role in ("embedding", "logits")]:
        size = elements * ELEMENT_BYTES
        regions[layer, role] = (end, size)
        end += size
    # Per-layer RMSNorm, Q/K scales, final RMSNorm and the shared RoPE table.
    end += (LAYERS * (2 * HIDDEN + 2 * D) + HIDDEN + 40960 * D) * ELEMENT_BYTES
    return regions, end


def immutable_objects(options):
    """Map stable object names to disjoint HBM reservations and immutable source ranges."""
    sizes = {}
    for layer in range(LAYERS):
        for role in ("oproj", "gate_up", "down"):
            sizes[f"layer.{layer}.{role}"] = math.prod(GEMMS[role])*ELEMENT_BYTES
        for role in ("norm1", "norm2"):
            sizes[f"layer.{layer}.{role}"] = HIDDEN*ELEMENT_BYTES
        sizes[f"layer.{layer}.qknorm"] = 2*D*ELEMENT_BYTES
    sizes.update(embedding=VOCAB*HIDDEN*ELEMENT_BYTES, logits=VOCAB*HIDDEN*ELEMENT_BYTES,
                 final_norm=HIDDEN*ELEMENT_BYTES, rope=CONTEXT_LIMIT*D*ELEMENT_BYTES)
    unknown = options.object_routes.keys() - sizes.keys() - {
        f"layer.{layer}.qkv" for layer in options.qkv_object_routes
    }
    if unknown:
        raise ValueError(f"Unknown immutable objects: {sorted(unknown)}")
    objects = []
    offset = 0
    for name, size in sizes.items():
        objects.append((name, offset, size, options.object_routes.get(name, "hbm"), 0))
        offset += math.ceil(size/PAGE_BYTES)*PAGE_BYTES
    for name, prefix in options.readonly_prefixes.items():
        tokens = prefix["tokens"]
        size = LAYERS*2*tokens*KV_HEADS*D*ELEMENT_BYTES
        objects.append((f"prefix.{name}", offset, size, prefix["route"], tokens))
        offset += math.ceil(size/PAGE_BYTES)*PAGE_BYTES
    return objects, offset


def node_service(node, m, past, *, grouped_qkv=False):
    """Return compute nanoseconds and local traffic outside the address replay."""
    role = node["role"]
    if role == "qkv" and not grouped_qkv:
        return 0, 0, 0, 0
    if role in GEMMS:
        _, ns, read, write = dense(node, m, role, "dependencies", compute_only=True)
        serial_splits = node["grid"][2] if role != "logits" and not node.get("parallel_splits") else 1
        accumulator_read = m * GEMMS[role][0] * ELEMENT_BYTES * (serial_splits - 1)
        return ns, read + accumulator_read, write, accumulator_read
    if role in {"kv_store", "kv_pack_k", "kv_pack_v"}:
        # Tensor payloads travel through the address-level KV copy in the worker.
        return estimate(node, m, past), m * 8 if role == "kv_store" else 0, 0, 0
    if role in {"prefill_attention", "decode_attention_tiles", "decode_attention_reduce"}:
        program, _, read, write = attention(node, m, past, role, "dependencies", None)
        if role == "decode_attention_reduce":
            return critical(program, compute_only=True) * 1000 / HW["sm_mhz"], read, write, 0
        # Unique K/V tensor reads are issued by the worker using SGLang slots.
        return estimate(node, m, past), m * HEADS * D * ELEMENT_BYTES, write, 0
    if role == "infrastructure_kernel":
        # Queued GPU setup kernels retain their launch and dependency, with the empty-node service below.
        return 0, 0, 0, 0
    base_role = "splitk_init" if role.startswith("splitk_init:") else role
    _, ns, read, write = elementwise(node, m, base_role, "dependencies", compute_only=True)
    return ns, read, write, 0


def metadata_service(node, m, past):
    kernel = node["kernel"]
    if kernel == "create_flashinfer_kv_indices_triton":
        # One CTA, looping over blocks of 512 int32 entries. Index address
        # construction and the mask share the integer issue pipeline.
        entries = past + m
        iters = math.ceil(entries / 512)
        warps = math.ceil(math.prod(node["block"]) / 32)
        vector_steps = math.ceil(min(512, entries) / (warps * 32))
        issue_cycles = iters * (6 + 4 * vector_steps) * warps / HW["warp_issue"]
        return kernel, issue_cycles * 1000 / HW["sm_mhz"], 4 * entries, 8 * entries
    roles = {"DeviceScanInitKernel": "logit_scan_init",
             "DeviceScanKernel": "logit_scan",
             "get_num_kv_splits_triton": "logit_scan",
             "unrolled_elementwise_kernel": "logit_meta",
             "vectorized_elementwise_kernel": "logit_select_index"}
    if kernel in roles:
        _, ns, reads, writes = elementwise(node, m, roles[kernel], "dependencies", compute_only=True)
        return kernel, ns, reads, writes
    return "", 0, 0, 0


@lru_cache(maxsize=256)
def decode_attention_service(kernel, steps):
    if kernel == "_fwd_grouped_kernel_stage1":
        # K/V traffic is timed by the shared cache and supply model.
        compute = dict(HW, l2_lookup_ns=0, hbm_extra_ns=0)
        return replay_cta(stage1_instruction_path(steps), 4, compute, 0, "decode_attention_tiles")
    # A grouped input read pays its first lookup through the cache. The SASS
    # chain also needs the ordering of the later dependent loads within the CTA.
    return max(0, replay_cta(stage2_instruction_path(steps), 4, HW, 0, "decode_attention_reduce")
               - HW["l2_lookup_ns"])


class ModelPlan:
    worker_mode = "model"
    def __init__(self):
        self.dense = load(BENCHMARK / "ir/dense_launches.json")
        frames = load(BENCHMARK / "profile_inputs.json")
        self.templates = {name: next(frame for frame in frames if frame["phase"] == code)
                          for name, code in (("prefill", "P"), ("decode", "D"))}
        self.entry_ns = load(BENCHMARK / "prediction_contract.json")["eager_node_ns"]
        self.decode_releases_path = BENCHMARK / "dispatch/driver_releases.json"
        releases = load(self.decode_releases_path)["offsets_ns"]
        if (not releases or len(releases) != len(self.templates["decode"]["nodes"])
                or any(not math.isfinite(t) or t < 0 for t in releases)
                or any(first > second for first, second in zip(releases, releases[1:]))):
            raise ValueError("Invalid archived eager Decode submission timeline")
        self.decode_release_fs = tuple(round(t * FS_PER_NS) for t in releases)
        self.weights, self.weight_bytes = local_weights()

    @lru_cache(maxsize=32)
    def layout(self, phase, m):
        launches = self.dense.get(f"{m}:qkv", ())
        candidates = [node for node in launches if node["role"] == "qkv"]
        if len(candidates) != 1:
            raise ValueError(f"No captured Qwen3 QKV dispatch for {phase} M={m}")
        node = candidates[0]
        if ((phase == "decode" and (m != 1 or node["symbol"] != DECODE_SYMBOL))
                or (phase == "prefill" and m <= 1)
                or node["grid"][2] != 1 or sm_slots(node) != 1):
            raise ValueError(f"Unsupported Qwen3 QKV dispatch for {phase} M={m}")
        case = captured_qkv(m, node["symbol"])
        return header(case) + hardware_line(case)

    @lru_cache(maxsize=32)
    def step(self, phase, m, past):
        layout = self.layout(phase, m)
        nodes = forward_nodes(self.templates[phase], self.dense, m, all_layers=True)
        if phase == "decode":
            # Bind the CPU trace by launch signature, including memsets and reductions.
            fields = ("kind", "layer", "symbol", "grid", "block")
            captured = self.templates[phase]["nodes"]
            if len(nodes) != len(captured) or any(
                    n[field] != ref[field] for n, ref in zip(nodes, captured) for field in fields):
                raise ValueError("Eager Decode launch order differs from the archived CPU timeline")
            releases = self.decode_release_fs
        else:
            releases = (0,) * len(nodes)
        for role in ("qkv", "kv_store", "prefill_attention" if phase == "prefill" else "decode_attention_tiles"):
            if [n["layer"] for n in nodes if n["role"] == role] != list(range(LAYERS)):
                raise ValueError(f"Incomplete Qwen3 graph at {role}")
        services = []
        for node, release in zip(nodes, releases, strict=True):
            role, layer = node["role"], node["layer"]
            ns, read, write, accum = node_service(node, m, past)
            panels = 1
            if phase == "prefill" and role in {"oproj", "gate_up", "down"}:
                _, _, tile_k, stages = tile_from_symbol(node["kernel"], role)
                if stages > 1:
                    panels = math.ceil(GEMMS[role][1] / (tile_k * node["grid"][2]))
            offset, weight = self.weights.get((layer, role), (0, 0))
            if role == "embedding":
                weight = m * HIDDEN * ELEMENT_BYTES
            services.append(dict(role=role, layer=layer, release_fs=release, modeled_ns=ns + self.entry_ns,
                                 read_bytes=read - weight, write_bytes=write,
                                 weight_offset=offset, weight_bytes=weight, panels=panels,
                                 accumulator_read=accum))
        return layout, services

    def workspace_bytes(self, max_prefill, kv_slots):
        # The serial stream reuses this window across nodes. Include the largest
        # Prefill and a Decode at the configured KV pool limit.
        _, prefill = self.step("prefill", max_prefill, 0)
        _, decode = self.step("decode", 1, kv_slots - 1)
        return max(n["read_bytes"] + n["write_bytes"] for n in prefill + decode)


class CapturedHBMPlan(ModelPlan):
    """Use captured GPU launches and host releases with local HBM KV and routed QKV weights."""

    worker_mode = "model-hbm-capture"

    def __init__(self, capture, attention_calibration=None, read_options=None, *, serve_requests=False):
        capture = Path(capture)
        self.capture = load(capture)
        self.attention_model = None
        self.options = None
        self.explicit_dispatch = False
        self.serve_requests = serve_requests
        if attention_calibration is not None and not self.serve_requests:
            calibration = load(Path(attention_calibration))
            if (calibration["schema"] != 1
                    or calibration["capture_sha256"] != sha256(capture.read_bytes()).hexdigest()):
                raise ValueError("Prefill Attention calibration does not match the captured workload")
            self.attention_model = PrefillAttention(**calibration["parameters"])
            self.worker_mode = "model-hbm-attention"
        if read_options is not None:
            if self.attention_model is None and not self.serve_requests:
                raise ValueError("Hybrid read options require a calibrated captured workload")
            options_path = Path(read_options).resolve()
            self.options = ReadOptions(load(options_path), LAYERS, serve_requests=self.serve_requests,
                                       base_dir=options_path.parent)
            self.explicit_dispatch = bool(
                self.options.address_qkv_layers and self.options.qkv_dispatch != "linear"
            )
            self.worker_mode = "model-hybrid-read-dispatch" if self.explicit_dispatch else "model-hybrid-read"
            if self.options.qkv_prefetch:
                self.worker_mode = "model-hybrid-read-prefetch"
        if self.serve_requests:
            self.options = self.options or ReadOptions({}, LAYERS, serve_requests=True)
            self.worker_mode = ("model-hybrid-service-compact-l2" if self.options.compact_local_l2
                                else "model-hybrid-service")
            if self.options.demand_replay:
                self.worker_mode = "model-hybrid-service-demand"
            if self.options.attention_resident:
                self.worker_mode = "model-hybrid-service-resident-cta"
            if self.options.trace_files:
                self.worker_mode = "model-hybrid-service-attention-trace"
        self.lengths = sorted(map(int, self.capture["prefill"]))
        if not self.lengths or set(self.capture["prefill"]) != set(self.capture["decode"]):
            raise ValueError("Captured workloads require matching Prefill and Decode request lengths")
        self.entry_ns = load(BENCHMARK / "prediction_contract.json")["eager_node_ns"]
        self.weights, self.weight_bytes = local_weights()
        if self.serve_requests:
            self.objects, self.weight_bytes = immutable_objects(self.options)
            self.qkv_launches = load(BENCHMARK / "ir/dense_launches.json")
            self.max_attention_splits = max(n["grid"][2] for entry in self.capture["decode"].values()
                                            for n in entry["nodes"] if n["role"] == "decode_attention_tiles")
        elif self.options and (self.options.object_routes or self.options.readonly_prefixes
                               or self.options.compact_local_l2 or self.options.demand_replay):
            raise ValueError("Immutable objects and memory replay options require the Hybrid service worker")

    def template(self, phase, m, past):
        if phase == "prefill":
            if m <= 0 or past < 0 or m + past > CONTEXT_LIMIT or (past and not self.serve_requests):
                raise ValueError(f"No captured Prefill dispatch for M={m}, past={past}")
            if str(m) in self.capture[phase]:
                return self.capture[phase][str(m)], 1
            if self.serve_requests:
                source = self.lengths[min(bisect_left(self.lengths, m), len(self.lengths)-1)]
                return self.prefill_tail(m, source), 1
            raise ValueError(f"No captured Prefill dispatch for M={m}, past={past}")
        index = bisect_right(self.lengths, past) - 1
        if (phase != "decode" or m != 1 or not 0 <= past < CONTEXT_LIMIT
                or (index < 0 and not self.serve_requests)):
            raise ValueError(f"No captured single-token Decode for M={m}, past={past}")
        length = self.lengths[max(0, index)]
        return self.capture[phase][str(length)], max(1, past-length+1)

    @lru_cache(maxsize=32)
    def prefill_tail(self, m, source):
        """Keep the captured kernel family and resize only shape-dependent launches."""
        template = self.capture["prefill"][str(source)]
        nodes = []
        split_tiles = {}
        for node in template["nodes"]:
            role = node["role"]
            grid = node["grid"].copy()
            if role in GEMMS and role != "logits":
                tm, tn, _, _ = tile_from_symbol(node["kernel"], role)
                if grid[:2] != [math.ceil(GEMMS[role][0]/tn), math.ceil(source/tm)]:
                    raise ValueError(f"Unsupported captured {role} grid for the Prefill tail")
                grid[1] = math.ceil(m/tm)
                split_tiles[node["layer"], role] = (
                    grid[0]*node["grid"][1], grid[0]*grid[1],
                )
            elif role == "prefill_attention":
                grid[2] = math.ceil(m/128)
            elif role in {"norm1", "norm2", "final_norm", "kv_store"}:
                grid[0] = math.ceil(m/2)
            elif role in {"qknorm", "rope"}:
                grid[0] = min(grid[0], 5*m)
            elif role in {"embedding", "kv_pack_k", "kv_pack_v", "activation"}:
                if grid[0] % source:
                    raise ValueError(f"Unsupported captured {role} grid for the Prefill tail")
                grid[0] = grid[0]//source * m
            elif node["kernel"] == "_small_copy_kernel":
                if source % grid[1]:
                    raise ValueError("Unsupported captured copy grid for the Prefill tail")
                grid[1] = math.ceil(m/(source//grid[1]))
            elif role.startswith("splitk_reduce:"):
                grid[0] = max(1, math.ceil(grid[0]*m/source))
            nodes.append(dict(node, grid=grid))
        for node in nodes:
            if node["role"].startswith("splitk_init:"):
                before, after = split_tiles[node["layer"], node["role"].split(":")[1]]
                if node["bytes"] != before*4:
                    raise ValueError("Unsupported captured Split-K semaphore size for the Prefill tail")
                node["bytes"] = after*4
        result = dict(template, nodes=nodes, dispatch_prefill_tokens=source)
        exact_qkv = self.qkv_launches.get(f"{m}:qkv")
        if exact_qkv:
            result = self.apply_qkv_dispatch(result, exact_qkv)
        return result

    @staticmethod
    def apply_qkv_dispatch(template, qkv):
        """Use the recorded QKV launch when only the rest of the forward shape is derived."""
        if [item["role"] for item in qkv] not in (["qkv"], ["splitk_init:qkv", "qkv"]):
            raise ValueError("Unsupported archived QKV dispatch sequence")
        nodes, offsets = [], []
        semaphores = {}
        for index, node in enumerate(template["nodes"]):
            role, layer = node["role"], node["layer"]
            if role == "splitk_init:qkv":
                semaphores[layer] = index
            elif role == "qkv":
                for item in qkv:
                    nodes.append(dict(node, **(item | {"layer": layer})))
                    offsets.append(semaphores.get(layer, index) if item["role"] == "splitk_init:qkv" else index)
            else:
                nodes.append(node)
                offsets.append(index)
        return dict(template, nodes=nodes, qkv_launch_origin="archive_exact_shape",
                    releases_ns={step: [timeline[i] for i in offsets]
                                 for step, timeline in template["releases_ns"].items()})

    def layout_for(self, nodes, m, *, include_dispatch=False):
        node = next(n for n in nodes if n["role"] == "qkv")
        n, k = GEMMS["qkv"]
        tm, tn, tk, stages = tile_from_symbol(node["kernel"], "qkv")
        if node["grid"][2] != 1 and (not self.serve_requests or node.get("parallel_splits")):
            raise ValueError("This worker supports non-Split-K and, in service mode, serial Split-K QKV")
        geometry = (m, n, k, tm, tn, tk, stages, math.ceil(n/tn), math.ceil(m/tm), node["grid"][2])
        opcodes = {"HMMA": 0, "LDSM": 0}
        if self.options and self.options.address_qkv_layers:
            fields = ("symbol", "grid", "block", "registers", "smem")
            for candidate in nodes:
                if (candidate["role"] == "qkv" and candidate["layer"] in self.options.address_qkv_layers
                        and any(candidate[f] != node[f] for f in fields)):
                    raise ValueError("Address replay requires identical QKV launch signatures within the step")
            x, y, z = node["grid"]
            if node["symbol"] == DECODE_SYMBOL and m == 1 and (x, y) == (8, 12):
                x, y = x*y, 1
            if (x, y) != geometry[-3:-1]:
                raise ValueError("Captured QKV grid does not match the address replay layout")
            opcodes = qkv_instruction_evidence(node["symbol"])["ops"]
        hardware = hardware_line({"launch": node, "opcodes": opcodes})
        layout = " ".join(map(str, geometry)) + "\n" + hardware
        if include_dispatch:
            order = (prefill_qkv_dispatch(node, m, tm, include_long=self.options.qkv_dispatch == "locality_long")
                     if self.explicit_dispatch else ())
            layout += dispatch_wire(order)
        return layout

    def layout(self, phase, m):
        template, _ = self.template(phase, m, 0 if phase == "prefill" else self.lengths[0])
        return self.layout_for(template["nodes"], m)

    @lru_cache(maxsize=32)
    def step(self, phase, m, past):
        template, step = self.template(phase, m, past)
        nodes = template["nodes"]
        samples = {int(k): v for k, v in template["releases_ns"].items()}
        indices = sorted(samples)
        if self.serve_requests and phase == "decode" and indices:
            # 主机发布节奏可复用本派发末次样本。KV 访问使用请求的实际 past。
            step = max(indices[0], min(step, indices[-1]))
        if not indices or not indices[0] <= step <= indices[-1]:
            raise ValueError(f"Missing eager submission offsets for {phase} step {step}")
        if step in samples:
            offsets = samples[step]
        else:
            index = bisect_right(indices, step)
            low, high = indices[index-1:index+1]
            fraction = (step-low)/(high-low)
            offsets = [a+(b-a)*fraction for a,b in zip(samples[low], samples[high], strict=True)]
        if (len(offsets) != len(nodes) or any(not math.isfinite(t) or t < 0 for t in offsets)
                or any(a > b for a,b in zip(offsets, offsets[1:]))):
            raise ValueError("Invalid captured eager submission sequence")

        releases = [round(offset*FS_PER_NS) for offset in offsets]
        host = (self.options.host_plan(releases, phase, past) if self.options
                else [(0, -1, 0)] * len(nodes))
        services = []
        estimates = {}
        decode_splits = 0
        for node, release, host_event in zip(nodes, releases, host, strict=True):
            role, layer = node["role"], node["layer"]
            if role == "decode_attention_tiles":
                decode_splits = node["grid"][2]
            key = (role, node["kernel"], *node["grid"], *node["block"], node.get("bytes"),
                   node.get("parallel_splits"), node.get("registers"), node.get("smem"),
                   decode_splits if role == "decode_attention_reduce" else 0)
            if key not in estimates:
                ns, read, write, accum = node_service(node, m, past, grouped_qkv=True)
                attention_traffic = (0, 0, 0)
                iteration_ns, v_issue_ns = 0, 0
                if self.attention_model is not None and role == "prefill_attention" and not self.serve_requests:
                    ns, *attention_traffic = self.attention_model.service(node, m, past)
                elif self.serve_requests and role in {"prefill_attention", "decode_attention_tiles"}:
                    program, _, _, _ = attention(node, m, past, role, "dependencies", None)
                    iteration_ns = critical(program, compute_only=True)*1000/HW["sm_mhz"]
                    if role == "prefill_attention":
                        v_issue_ns = critical(program, compute_only=True, through="online_exp")*1000/HW["sm_mhz"]
                        tiles = math.ceil(m/128)
                        ns = rolling((HEADS, math.ceil((past + min(m, tile*128))/128)*iteration_ns)
                                     for tile in range(1, tiles+1))
                    else:
                        ns = math.ceil((past+1)/(32*node["grid"][2]))*iteration_ns
                if self.serve_requests and phase == "decode" and self.options.decode_pipelined:
                    kernel = node["kernel"]
                    if role == "decode_attention_tiles" and kernel == "_fwd_grouped_kernel_stage1":
                        ns = decode_attention_service(kernel, math.ceil((past+1)/(32*node["grid"][2])))
                    elif role == "decode_attention_reduce" and kernel == "_fwd_kernel_stage2" and 1 <= decode_splits <= 8:
                        split_tokens = 32 * math.ceil((past+1)/(32*decode_splits))
                        ns = decode_attention_service(kernel, math.ceil((past+1)/split_tokens))
                estimates[key] = ns, read, write, accum, attention_traffic, iteration_ns, v_issue_ns
            ns, read, write, accum, attention_traffic, iteration_ns, v_issue_ns = estimates[key]
            wire_role = role
            if self.options and self.options.metadata_replay and role == "infrastructure_kernel":
                subtype, ns, read, write = metadata_service(node, m, past)
                if subtype:
                    wire_role = f"{role}:{subtype}"
            if role == "qkv" and self.options and layer in self.options.address_qkv_layers:
                ns, read, write, accum = 0, 0, 0, 0
            offset, weight = self.weights.get((layer, role), (0, 0))
            if role == "embedding":
                weight = m * HIDDEN * ELEMENT_BYTES
            panels = 1
            if role == "qkv" or phase == "prefill" and role in {"oproj", "gate_up", "down"}:
                _, _, tile_k, depth = tile_from_symbol(node["kernel"], role)
                if depth > 1:
                    panels = math.ceil(GEMMS[role][1]/(tile_k*node["grid"][2]))
            attention_mode, attention_heads, gemm_geometry = 0, 1, (0,) * 8
            wave_depth = 0
            wave_partitions = False
            attention_ctas = (0, 0, 0, 0)
            if self.options and phase == "prefill":
                if role == "prefill_attention" and self.options.attention_resident:
                    if tuple(node["grid"]) != (1, HEADS, math.ceil(m/128)):
                        raise ValueError("Unsupported Grid for resident CTA Attention replay")
                    active_ctas = min(math.prod(node["grid"]), HW["sms"]*sm_slots(node))
                    attention_ctas = (active_ctas, iteration_ns, v_issue_ns, self.entry_ns)
                if role == "prefill_attention" and layer in self.options.attention_layers:
                    attention_mode = 1 if self.options.attention_mode == "head" else 2
                    attention_heads = self.options.attention_heads_per_wave
                gemm_layers, k_panels, order = self.options.gemm_replay.get(role, ((), 0, ""))
                if layer in gemm_layers:
                    tm, tn, tk, stages = tile_from_symbol(node["kernel"], role)
                    n, _ = GEMMS[role]
                    gx, gy, gz = node["grid"]
                    serial_down = role == "down" and not node.get("parallel_splits")
                    if (gz == 1 or serial_down) and (gx, gy) == (math.ceil(n/tn), math.ceil(m/tm)):
                        m_group = max(1, 1024//tm) if order == "locality" else 0
                        if role == "oproj" and self.options.oproj_wave_issue != "legacy":
                            wave_depth = 1
                            if self.options.oproj_wave_issue in ("stages", "partitions"):
                                k_panels = 1
                                wave_depth = max(1, stages - 1)
                                wave_partitions = self.options.oproj_wave_issue == "partitions"
                        gemm_geometry = (tm, tn, tk, gx, gy, HW["sms"]*sm_slots(node), k_panels, m_group)
                    elif role == "gate_up":
                        raise ValueError("gate/up tile replay requires a captured non-Split-K Grid")
                parallel_down = role == "down" and layer in self.options.parallel_down_layers and node.get("parallel_splits")
                async_gemm = layer in self.options.prefill_async_gemm.get(role, ()) and node["grid"][2] == 1
                if parallel_down or async_gemm:
                    tm, tn, tk, stages = tile_from_symbol(node["kernel"], role)
                    n, _ = GEMMS[role]
                    gx, gy, gz = node["grid"]
                    resident = HW["sms"] * sm_slots(node)
                    # One M tile shares the A panel and all CTAs fit in one resident wave.
                    if (gz == (parallel_down if parallel_down else 1) and gy == math.ceil(m/tm) == 1
                            and gx == math.ceil(n/tn) and gx*gy*gz <= resident and stages > 1):
                        # Zero K panels per group identifies per-panel async scheduling on the wire.
                        packed = async_gemm or self.options.parallel_down_stream_weights
                        gemm_geometry = (tm, tn, tk, gx, gy, resident, 0, 0, stages, gz, int(packed))
                        wave_depth = 0
                        wave_partitions = False
            services.append(dict(role=wire_role, layer=layer, release_fs=release,
                                 modeled_ns=ns+self.entry_ns, read_bytes=read-weight, write_bytes=write,
                                 weight_offset=offset, weight_bytes=weight, panels=panels, accumulator_read=accum,
                                 pipeline_groups=self.pipeline_groups(node, panels),
                                 attention_traffic=attention_traffic, host_event=host_event,
                                 memory_replay=(attention_mode, attention_heads, *gemm_geometry[:8], wave_depth,
                                                int(wave_partitions), *gemm_geometry[8:]),
                                 attention_ctas=attention_ctas))
        include_dispatch = self.explicit_dispatch or self.serve_requests or self.worker_mode == "model-hybrid-read-prefetch"
        return self.layout_for(nodes, m, include_dispatch=include_dispatch), services

    def pipeline_groups(self, node, panels):
        if not self.serve_requests:
            return 1
        if panels > 1:
            return panels
        if node["role"] == "decode_attention_tiles":
            return node["grid"][2]
        if node["kind"] != "KERNEL":
            return 1
        return math.ceil(math.prod(node["grid"])/(HW["sms"]*sm_slots(node)))

    def workspace_bytes(self, max_prefill, kv_slots):
        if self.serve_requests:
            longest = min(40960, kv_slots)
            chunks = {m for m in self.lengths if m <= max_prefill} | {max_prefill}
            # The single-request tail can use a different captured launch family.
            chunks.update(m-1 for m in self.lengths if 1 < m <= max_prefill)
            steps = [self.step("prefill", m, longest-m)[1] for m in chunks]
            steps.append(self.step("decode", 1, longest-1)[1])
            return max(n["read_bytes"] + n["write_bytes"] for nodes in steps for n in nodes)
        _, prefill = self.step("prefill", max_prefill, 0)
        _, decode = self.step("decode", 1, max_prefill)
        return max(n["read_bytes"]+n["write_bytes"] for n in prefill+decode)


class NativeModel:
    def __init__(self, worker, plan, out, *, max_prefill, kv_slots, placement, route,
                 credits=32, replica_pages=24576, lhb_pages=None,
                 hbm_bytes=DEFAULT_HBM_BYTES, timeout=600):
        sram = plan.options.sram if plan.options else None
        if lhb_pages is None:
            lhb_pages = replica_pages if sram is None else sram["lhb_bytes"] // PAGE_BYTES
        if route not in {"hbm", "staged", "direct"} or kv_slots < max_prefill:
            raise ValueError("Invalid Qwen3 route or KV capacity")
        if (min(credits, replica_pages, hbm_bytes) <= 0 or lhb_pages < 0
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Native worker limits must be positive and finite")
        if sram is not None and lhb_pages * PAGE_BYTES + sram["rx_bytes"] + sram["tx_bytes"] > sram["capacity_bytes"]:
            raise ValueError("LHB, TX and RX exceed SRAM capacity with the LHB page override")
        if len(set(placement)) != len(placement) or any(not 0 <= i < LAYERS for i in placement):
            raise ValueError("Invalid QKV placement")
        config = plan.layout("prefill", max_prefill)
        workspace = plan.workspace_bytes(max_prefill, kv_slots)
        config += f"{LAYERS} {kv_slots} {len(placement)} {hbm_bytes} {lhb_pages} {plan.weight_bytes} {workspace}\n"
        config += " ".join(map(str, placement)) + "\n"
        versions = {"model-hybrid-service": "9", "model-hybrid-service-compact-l2": "9",
                    "model-hybrid-service-demand": "10",
                    "model-hybrid-service-resident-cta": "14",
                    "model-hybrid-service-attention-trace": "15",
                    "model-hybrid-read-prefetch": "6", "model-hybrid-read-dispatch": "5",
                    "model-hybrid-read": "4", "model-hbm-attention": "3"}
        version = versions.get(plan.worker_mode, "2")
        self.attention_resident = version in ("14", "15")
        self.demand = version in ("10", "14", "15")
        self.service = version == "9" or self.demand
        self.advanced = self.service or version in ("4", "5", "6")
        self.corrected_attention = not self.service and (self.advanced or version == "3")
        if self.advanced:
            flags = f"{int(self.corrected_attention)} {int(bool(plan.options.qkv_prefetch))}\n" if self.service else ""
            if self.demand:
                flags += f"{int(plan.options.compact_local_l2)}\n"
            chosen_qkv = None
            if self.service and plan.options.qkv_object_routes:
                current = plan.options.layer_routes
                if current is None:
                    current = dict.fromkeys(placement, route)
                chosen_qkv = current | plan.options.qkv_object_routes
            config += plan.options.wire(service_features=flags, qkv_routes=chosen_qkv)
        if self.service:
            config += f"{plan.max_attention_splits} {len(plan.objects)}\n"
            config += "".join(" ".join(map(str, obj)) + "\n" for obj in plan.objects)
        if version == "15":
            selected = sorted(plan.options.trace_layers)
            config += f"{len(selected)} {len(plan.options.trace_files)}\n"
            config += " ".join(map(str, selected)) + "\n"
            config += "".join(json.dumps(str(path), ensure_ascii=False) + "\n" for path in plan.options.trace_files)
        self.plan, self.timeout = plan, timeout
        self.log = (out / "native.log").open("x", encoding="utf-8")
        command = [str(worker), plan.worker_mode, route, str(credits), str(replica_pages), str(out)]
        if version == "15" and plan.options.attention_local_l1:
            command.append("--local-l1")
        if version == "15" and plan.options.attention_trace_fallback:
            command.append("--attention-trace-fallback")
        if self.service and plan.options.decode_pipelined:
            command.append("--decode-stream")
        if self.service and plan.options.activation_pipelined:
            command.append("--activation-stream")
        if self.service and plan.options.metadata_replay:
            command.append("--metadata-replay")
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, bufsize=1,
            )
            expected = ["READY", version, "2"] if self.demand else ["READY", version]
            reply = self.exchange(config)
            if reply != expected:
                raise RuntimeError(f"Hybrid worker protocol mismatch: expected {expected}, got {reply}. "
                                   "Build the worker from the matching v3 runtime.")
        except BaseException:
            self.close()
            raise

    def exchange(self, payload):
        if self.process.poll() is not None:
            raise RuntimeError(f"Hybrid model worker exited. See {self.log.name}")
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], self.timeout)[0]:
            raise TimeoutError(f"Hybrid model worker timed out. See {self.log.name}")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Hybrid model worker exited. See {self.log.name}")
        return line.split()

    def predict(self, *, phase, start_fs, past, slots, fresh, request=None, prefix=None, token_ids=None):
        layout, nodes = self.plan.step(phase, len(slots), past)
        header = f"RUN {start_fs} {int(fresh)} {phase} {past} {len(nodes)}"
        if self.service:
            if type(request) is not int or request <= 0:
                raise ValueError("The service worker needs a positive request identity")
            if prefix is not None and (not fresh or prefix not in self.plan.options.readonly_prefixes
                                       or self.plan.options.readonly_prefixes[prefix]["tokens"] != past):
                raise ValueError("A fresh request must bind a registered prefix with the same length")
            if token_ids is None:
                token_ids = tuple(range(past, past+len(slots)))
            if len(token_ids) != len(slots) or any(type(token) is not int or not 0 <= token < VOCAB for token in token_ids):
                raise ValueError("Invalid Qwen3 token ids")
            header += f" {request} {prefix or '-'}"
        wire = header + "\n" + layout
        wire += " ".join(map(str, slots)) + "\n"
        if self.service:
            wire += " ".join(map(str, token_ids)) + "\n"
        wire += "".join(
            f"{-1 if n['layer'] is None else n['layer']} {n['role']} {n['release_fs']} {n['modeled_ns']:.12g} "
            f"{n['read_bytes']} {n['write_bytes']} {n['weight_offset']} {n['weight_bytes']} "
            f"{n['panels']} {n['accumulator_read']}"
            + (" " + " ".join(map(str, n["attention_traffic"])) if self.corrected_attention else "")
            + (" " + " ".join(map(str, n["host_event"])) if self.advanced else "")
            + (f" {n['pipeline_groups']}" if self.service else "")
            + (" " + " ".join(map(str, n["memory_replay"])) if self.demand else "")
            + (" " + " ".join(map(str, n["attention_ctas"])) if self.attention_resident else "")
            + "\n"
            for n in nodes
        )
        result = self.exchange(wire)
        if len(result) != 4 or result[0] != "OK":
            raise RuntimeError(f"Malformed Hybrid worker response {result!r}")
        end, pages, count = map(int, result[1:])
        if end < start_fs or pages < 0 or count != len(nodes):
            raise RuntimeError("Hybrid worker did not finish the submitted graph")
        return end, pages, count

    def retire(self, request):
        if not self.service or self.exchange(f"DROP {request}\n") != ["DROPPED", str(request)]:
            raise RuntimeError("Hybrid worker did not release the request")

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            self.log.close()
            return
        try:
            if process.poll() is None:
                try:
                    process.stdin.write("QUIT\n")
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            process.stdin.close()
            process.stdout.close()
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--routes", nargs="+", choices=("hbm", "staged", "direct"),
                        default=("hbm", "staged", "direct"))
    parser.add_argument("--hbf-layers", nargs="*", type=int, default=(0, 35))
    parser.add_argument("--prefill-tokens", type=int, default=431)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--replica-pages", type=int, default=24576)
    parser.add_argument("--lhb-pages", type=int)
    parser.add_argument("--hbm-bytes", type=int, default=DEFAULT_HBM_BYTES)
    parser.add_argument("--worker-timeout-s", type=float, default=600)
    args = parser.parse_args()
    if args.decode_steps <= 0:
        parser.error("Decode steps must be positive")
    if len(set(args.routes)) != len(args.routes):
        parser.error("Routes must be unique")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    worker = build_worker(output, SDK, SYSTEMC)
    capacity = args.prefill_tokens + args.decode_steps
    plan = ModelPlan()
    batches = []
    for route in args.routes:
        dest = output / route
        dest.mkdir()
        native = NativeModel(worker, plan, dest, max_prefill=args.prefill_tokens, kv_slots=capacity,
                             placement=args.hbf_layers, route=route, replica_pages=args.replica_pages,
                             lhb_pages=args.lhb_pages, hbm_bytes=args.hbm_bytes,
                             timeout=args.worker_timeout_s)
        try:
            clock, past = 0, 0
            for i in range(1 + args.decode_steps):
                phase, m = ("prefill", args.prefill_tokens) if i == 0 else ("decode", 1)
                end, pages, nodes = native.predict(phase=phase, start_fs=clock, past=past,
                                                   slots=range(past, past+m), fresh=i == 0)
                batches.append(dict(route=route, phase=phase, m=m, past=past, start_fs=clock,
                                    end_fs=end, duration_us=(end-clock)/1e9, hbf_pages=pages, nodes=nodes))
                print(json.dumps(batches[-1]), flush=True)
                clock, past = end, past+m
        finally:
            native.close()
    save_csv(output / "batches.csv", batches)
    save(output / "inputs.json", dict(prefill_tokens=args.prefill_tokens, decode_steps=args.decode_steps,
                                      hbf_layers=args.hbf_layers, replica_pages=args.replica_pages,
                                      lhb_pages=args.lhb_pages, hbm_bytes=args.hbm_bytes,
                                      worker_timeout_s=args.worker_timeout_s))


if __name__ == "__main__":
    main()
