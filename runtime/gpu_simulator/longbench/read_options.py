"""Read-path parameters and host dependency input for captured Qwen3 replay."""

from math import isfinite
from pathlib import Path



PORTS = {"hbm", "lhb", "rx", "hbf_return", "gpu_return"}
FS_PER_NS = 10**6
MAX_TICK = (1 << 64) - 1
PAGE_BYTES = 4096


def ticks(ns):
    if type(ns) not in (int, float) or not 0 <= ns < MAX_TICK / FS_PER_NS:
        raise ValueError("Read profile times must be finite nonnegative nanoseconds")
    result = round(ns * FS_PER_NS)
    if result >= MAX_TICK:
        raise ValueError("Read profile time exceeds the native clock")
    return result


def port_timing(name, spec):
    if not isinstance(spec, dict) or set(spec) - {"gbps", "latency_ns", "max_in_flight"}:
        raise ValueError(f"Invalid parameters for {name}")
    rate, limit = spec.get("gbps"), spec.get("max_in_flight", 0)
    if (type(rate) not in (int, float) or not isfinite(rate) or rate < 0
            or (rate == 0 and name not in {"hbf_return", "gpu_return"})
            or type(limit) is not int or not 0 <= limit < 1 << 32):
        raise ValueError(f"Invalid bandwidth or in-flight limit for {name}")
    return rate, ticks(spec.get("latency_ns", 0)), limit


def selected_layers(value, layers):
    if value == "all":
        return frozenset(range(layers))
    if (not isinstance(value, list) or any(type(i) is not int or not 0 <= i < layers for i in value)
            or len(set(value)) != len(value)):
        raise ValueError("Invalid memory replay layer selection")
    return frozenset(value)


def gemm_tile_options(data, layers, role):
    if not isinstance(data, dict) or set(data) - {"layers", "k_panels_per_group", "cta_order"}:
        raise ValueError(f"Invalid {role} replay options")
    panels = data.get("k_panels_per_group", 64)
    if type(panels) is not int or not 1 <= panels <= 64:
        raise ValueError(f"{role} K panels per group must be between 1 and 64")
    order = data.get("cta_order", "locality")
    if order not in ("locality", "linear"):
        raise ValueError(f"Unknown {role} CTA dispatch order")
    return selected_layers(data.get("layers", []), layers), panels, order


class ReadOptions:
    def __init__(self, data, layers, *, serve_requests=False, base_dir=None):
        if not isinstance(data, dict) or set(data) - {"ports", "layer_routes", "address_qkv_layers",
                                                      "host_timeline", "decode_syncs", "qkv_dispatch", "qkv_prefetch",
                                                      "object_routes", "readonly_prefixes", "compact_local_l2",
                                                      "attention_replay", "gate_up_replay", "oproj_replay", "down_replay",
                                                      "decode_replay", "activation_replay",
                                                      "memory_counters", "parallel_down_replay_layers",
                                                      "parallel_down_stream_weights", "prefill_async_gemm", "oproj_wave_issue",
                                                      "metadata_replay", "sram"}:
            raise ValueError("Unknown Hybrid read option")
        self.metadata_replay = data.get("metadata_replay", False)
        if type(self.metadata_replay) is not bool or (self.metadata_replay and not serve_requests):
            raise ValueError("Metadata replay requires the Hybrid request service")
        self.compact_local_l2 = data.get("compact_local_l2", False)
        if type(self.compact_local_l2) is not bool:
            raise ValueError("compact_local_l2 must be a boolean")
        self.memory_counters = data.get("memory_counters", False)
        if type(self.memory_counters) is not bool:
            raise ValueError("memory_counters must be a boolean")
        self.parallel_down_layers = selected_layers(data.get("parallel_down_replay_layers", []), layers)
        if self.parallel_down_layers and not serve_requests:
            raise ValueError("Parallel Split-K down replay requires the Hybrid request service")
        self.parallel_down_stream_weights = data.get("parallel_down_stream_weights", False)
        if type(self.parallel_down_stream_weights) is not bool or (self.parallel_down_stream_weights and not self.parallel_down_layers):
            raise ValueError("Parallel down streaming requires selected layers")
        async_gemm = data.get("prefill_async_gemm", {})
        if not isinstance(async_gemm, dict) or set(async_gemm) - {"oproj", "gate_up"} or (async_gemm and not serve_requests):
            raise ValueError("Async Prefill GEMM requires selected oproj/gate_up layers in the Hybrid request service")
        self.prefill_async_gemm = {role: selected_layers(selection, layers) for role, selection in async_gemm.items()}
        decode_replay = data.get("decode_replay", "grouped")
        if decode_replay not in ("grouped", "pipelined") or (decode_replay == "pipelined" and not serve_requests):
            raise ValueError("Pipelined Decode requires the Hybrid request service")
        self.decode_pipelined = decode_replay == "pipelined"
        activation_replay = data.get("activation_replay", "grouped")
        if (activation_replay not in ("grouped", "pipelined")
                or (activation_replay == "pipelined" and not serve_requests)):
            raise ValueError("Pipelined activation requires the Hybrid request service")
        self.activation_pipelined = activation_replay == "pipelined"
        attn = data.get("attention_replay", {})
        if not isinstance(attn, dict) or set(attn) - {"layers", "mode", "heads_per_wave", "schedule", "trace"}:
            raise ValueError("Invalid Attention replay options")
        self.attention_layers = selected_layers(attn.get("layers", []), layers)
        schedule = attn.get("schedule", "resident_cta" if serve_requests else "serial")
        if schedule not in ("serial", "resident_cta"):
            raise ValueError("Attention schedule must be serial or resident_cta")
        self.attention_resident = schedule == "resident_cta"
        self.attention_mode = attn.get("mode", "wave")
        self.attention_heads_per_wave = attn.get("heads_per_wave", 1)
        if (self.attention_mode not in ("head", "wave") or type(self.attention_heads_per_wave) is not int
                or self.attention_heads_per_wave not in (1, 2, 4)
                or (self.attention_mode == "head" and self.attention_heads_per_wave != 1)):
            raise ValueError("Invalid serial Attention head grouping")
        if self.attention_resident and set(attn) & {"layers", "mode", "heads_per_wave"}:
            raise ValueError("Resident Attention always replays one CTA per Query head in every layer")
        self.trace_layers = frozenset()
        self.trace_files = ()
        self.attention_local_l1 = False
        self.attention_trace_fallback = False
        if "trace" in attn:
            spec = attn["trace"]
            if (not serve_requests or not self.attention_resident or not isinstance(spec, dict)
                    or not {"layers", "files"} <= spec.keys()
                    or set(spec) - {"layers", "files", "local_l1", "missing_shape"}):
                raise ValueError("Attention trace requires resident CTA service and explicit layers/files")
            self.attention_local_l1 = spec.get("local_l1", False)
            if type(self.attention_local_l1) is not bool:
                raise ValueError("Attention trace local_l1 must be a boolean")
            missing_shape = spec.get("missing_shape", "error")
            if missing_shape not in ("error", "resident_cta"):
                raise ValueError("Attention trace missing_shape must be error or resident_cta")
            self.attention_trace_fallback = missing_shape == "resident_cta"
            self.trace_layers = selected_layers(spec["layers"], layers)
            paths = spec["files"]
            if (not self.trace_layers or not isinstance(paths, list) or not paths
                    or any(not isinstance(path, str) or not path or any(ord(c) < 32 for c in path)
                           for path in paths)):
                raise ValueError("Invalid Attention demand files")
            directory = Path(base_dir) if base_dir is not None else Path.cwd()
            self.trace_files = tuple((directory / path).resolve() for path in paths)
            if len(set(self.trace_files)) != len(self.trace_files) or any(not p.is_file() for p in self.trace_files):
                raise ValueError(f"Attention demand files must exist and be unique: {self.trace_files}")
        self.gemm_replay = {
            role: gemm_tile_options(data.get(option, {}), layers, role)
            for role, option in (("gate_up", "gate_up_replay"), ("oproj", "oproj_replay"), ("down", "down_replay"))
        }
        self.oproj_wave_issue = data.get("oproj_wave_issue", "legacy")
        if (self.oproj_wave_issue not in ("legacy", "resident", "stages", "partitions") or
                (self.oproj_wave_issue != "legacy" and (not serve_requests or not self.gemm_replay["oproj"][0]))):
            raise ValueError("Output projection wave issue requires selected oproj replay layers")
        ports = data.get("ports", {})
        if not isinstance(ports, dict) or set(ports) - PORTS:
            raise ValueError("Unknown Hybrid read port")
        self.ports = {name: port_timing(name, spec) for name, spec in ports.items()}
        self.sram = data.get("sram")
        self.sram_write = None
        self.lhb_macros = None
        if self.sram is not None:
            keys = {"capacity_bytes", "lhb_bytes", "tx_bytes", "rx_bytes"}
            if (not isinstance(self.sram, dict) or not keys <= self.sram.keys()
                    or set(self.sram) - keys - {"write_port", "lhb_macros"}):
                raise ValueError("SRAM requires capacity_bytes, lhb_bytes, tx_bytes and rx_bytes")
            if any(type(self.sram[key]) is not int or not 0 <= self.sram[key] <= MAX_TICK
                   or self.sram[key] % PAGE_BYTES for key in keys):
                raise ValueError("SRAM capacities must be nonnegative and aligned to 4 KiB")
            if sum(self.sram[key] for key in ("lhb_bytes", "tx_bytes", "rx_bytes")) > self.sram["capacity_bytes"]:
                raise ValueError("LHB, TX and RX exceed SRAM capacity")
            if self.sram.get("write_port") is not None:
                self.sram_write = port_timing("sram.write_port", self.sram["write_port"])
            if "lhb_macros" in self.sram:
                macros = self.sram["lhb_macros"]
                fields = ("bank_groups", "macros_per_group", "macro_width_bits", "clock_hz", "port_budget")
                optional = {"group_line_bytes", "utilization_numerator", "utilization_denominator"}
                if (not isinstance(macros, dict) or not set(fields) <= macros.keys()
                        or macros.keys() - set(fields) - optional
                        or any(type(value) is not int or not 0 < value <= MAX_TICK for value in macros.values())):
                    raise ValueError("LHB macro geometry requires positive integer parameters")
                groups, lanes, width_bits, clock, budget = (macros[key] for key in fields)
                width = width_bits // 8
                line = macros.get("group_line_bytes", lanes * width)
                numerator = macros.get("utilization_numerator", 1)
                denominator = macros.get("utilization_denominator", 1)
                if (groups * lanes >= 1 << 32 or 2 * groups * lanes > budget or width_bits % 8
                        or PAGE_BYTES % line or line % width or line // width > lanes):
                    raise ValueError("LHB lines must divide a page, fit the group width and fit the port budget")
                if numerator > denominator or denominator >= 1 << 32 or clock * numerator > MAX_TICK:
                    raise ValueError("Invalid LHB working utilization or clock rate")
                self.lhb_macros = (groups, lanes, width_bits, clock, budget, line, numerator, denominator)

        self.layer_routes = None
        if "layer_routes" in data:
            routes = data["layer_routes"]
            valid_layers = {str(i) for i in range(layers)}
            if (not isinstance(routes, dict) or set(routes) - valid_layers
                    or any(r not in ("hbm", "staged", "direct") for r in routes.values())):
                raise ValueError("Invalid per-layer HBF routes")
            self.layer_routes = {int(i): route for i, route in routes.items()}
        address = data.get("address_qkv_layers", [])
        if (not isinstance(address, list) or any(type(i) is not int or not 0 <= i < layers for i in address)
                or len(set(address)) != len(address)):
            raise ValueError("Invalid address-level QKV layers")
        self.address_qkv_layers = frozenset(address)
        self.object_routes = data.get("object_routes", {})
        if (not isinstance(self.object_routes, dict)
                or any(route not in ("hbm", "staged", "direct") for route in self.object_routes.values())):
            raise ValueError("Invalid immutable object routes")
        self.qkv_object_routes = {
            layer: self.object_routes[f"layer.{layer}.qkv"]
            for layer in range(layers) if f"layer.{layer}.qkv" in self.object_routes
        }
        if self.layer_routes is not None and any(
                layer in self.layer_routes and self.layer_routes[layer] != route
                for layer, route in self.qkv_object_routes.items()):
            raise ValueError("Conflicting object and layer routes for QKV")
        self.readonly_prefixes = data.get("readonly_prefixes", {})
        if not isinstance(self.readonly_prefixes, dict):
            raise ValueError("Invalid read-only prefix registry")
        for name, prefix in self.readonly_prefixes.items():
            if (not isinstance(name, str) or not name or name == "-" or not name.isascii()
                    or not all(c.isalnum() or c in "_-" for c in name)
                    or not isinstance(prefix, dict) or set(prefix) != {"tokens", "route"}
                    or type(prefix["tokens"]) is not int or not 0 < prefix["tokens"] < 40960
                    or prefix["route"] not in ("hbm", "staged", "direct")):
                raise ValueError(f"Invalid read-only prefix {name!r}")
        self.qkv_dispatch = data.get("qkv_dispatch", "locality")
        if self.qkv_dispatch not in ("locality", "linear", "locality_long"):
            raise ValueError("Unknown QKV dispatch order")
        self.qkv_prefetch = None
        if "qkv_prefetch" in data:
            config = data["qkv_prefetch"]
            fields = ("lookahead_layers", "pages_per_layer", "in_flight_pages")
            if (not isinstance(config, dict) or set(config) != set(fields)
                    or any(type(config[key]) is not int or not 0 < config[key] < 1 << 32 for key in fields)
                    or config["lookahead_layers"] >= layers
                    or config["in_flight_pages"] > config["pages_per_layer"]):
                raise ValueError("Invalid QKV prefetch budget")
            self.qkv_prefetch = tuple(config[key] for key in fields)
        mode = data.get("host_timeline", "recorded")
        if mode not in ("recorded", "events"):
            raise ValueError("Unknown host timeline mode")
        self.host_events = mode == "events"
        self.syncs = data.get("decode_syncs", {})
        if (not isinstance(self.syncs, dict) or (self.syncs and not self.host_events)
                or any(not isinstance(k, str) or not k.isascii() or not k.isdecimal() or k.startswith("0")
                       or not isinstance(group, list) for k, group in self.syncs.items())):
            raise ValueError("Decode synchronization points require the event-based host timeline")

    @property
    def demand_replay(self):
        return bool(self.memory_counters or self.attention_layers or self.attention_resident or self.parallel_down_layers
                    or any(self.prefill_async_gemm.values())
                    or any(layers for layers, _, _ in self.gemm_replay.values()))

    def wire(self, *, service_features="", qkv_routes=None):
        ports = "".join(f"{name} {rate} {latency} {limit}\n" for name, (rate, latency, limit) in self.ports.items())
        if self.sram is not None:
            layout = " ".join(str(self.sram[key]) for key in ("capacity_bytes", "tx_bytes", "rx_bytes"))
            write = " ".join(map(str, self.sram_write)) if self.sram_write is not None else ""
            ports += f"sram {layout} {int(self.sram_write is not None)} {write}\n"
            if self.lhb_macros is not None:
                ports += "lhb_macros " + " ".join(map(str, self.lhb_macros)) + "\n"
        selected = self.layer_routes if qkv_routes is None else qkv_routes
        routes = selected or {}
        mapping = "".join(f"{layer} {route}\n" for layer, route in routes.items())
        addresses = " ".join(map(str, sorted(self.address_qkv_layers)))
        prefetch = " ".join(map(str, self.qkv_prefetch)) + "\n" if self.qkv_prefetch else ""
        return (f"{len(self.ports)}\n{ports}{int(selected is not None)} {len(routes)}\n"
                f"{mapping}{len(self.address_qkv_layers)} {addresses}\n"
                f"{int(self.host_events)}\n{service_features}{prefetch}")

    def host_plan(self, releases, phase, past):
        if not self.host_events:
            return [(0, -1, 0)] * len(releases)
        gates = {}
        for entry in self.syncs.get(str(past), ()) if phase == "decode" else ():
            if not isinstance(entry, dict) or set(entry) != {"before_node", "wait_for_node", "recorded_wait_ns", "after_ns"}:
                raise ValueError("Invalid Decode synchronization entry")
            index, gate = entry["before_node"], entry["wait_for_node"]
            if (type(index) is not int or type(gate) is not int or not 0 <= gate < index < len(releases)
                    or index in gates):
                raise ValueError("Host synchronization must wait for an earlier GPU node")
            gates[index] = gate, ticks(entry["recorded_wait_ns"]), ticks(entry["after_ns"])
        previous = 0
        result = []
        for i, release in enumerate(releases):
            gate, recorded_wait, after = gates.get(i, (-1, 0, 0))
            before = release - previous - recorded_wait - after
            if before < 0:
                raise ValueError("Recorded wait and CPU work exceed the submission interval")
            result.append((before, gate, after))
            previous = release
        return result
