"""Replay one Qwen3 layer from Prefill through consecutive M=1 Decode steps."""
import argparse
from math import ceil, prod
from pathlib import Path

from ..references import BENCHMARK, SDK, SYSTEMC, load, save, save_csv
from .graph import workload_plan
from .model import GEMMS, HEADS, HW, critical, predict_node, rolling
from .run_qkv import (
    DECODE_SYMBOL, PREFILL_SYMBOL, archived_kernel_ns, build_worker, captured_qkv,
    hardware_line, header, run, sm_slots, validate_addresses,
)


EXPLICIT = {"qkv", "kv_store", "kv_pack_k", "kv_pack_v", "prefill_attention", "decode_attention_tiles"}


def estimate(node, tokens, past):
    role = node["role"]
    if role == "qkv":
        return 0
    candidate = dict(node, role="splitk_init") if role.startswith("splitk_init:") else node
    program, duration, _, _ = predict_node(candidate, tokens, past, "dependencies", None)
    if role not in EXPLICIT:
        return duration

    # The worker charges explicit L2/HBM service for these ranges.
    body = critical(program, simplified=True) * 1000 / HW["sm_mhz"]
    if role == "prefill_attention":
        return rolling((HEADS, (ceil(past / 128) + step) * body)
                       for step in range(1, ceil(tokens / 128) + 1))
    if role == "decode_attention_tiles":
        return ceil((past + tokens) / (32 * node["grid"][2])) * body
    return ceil(prod(node["grid"]) / HW["sms"]) * body


def forward_nodes(frame, dense, tokens, *, all_layers=False):
    nodes = []
    layers = frame["nodes"] if all_layers else [node for node in frame["nodes"] if node["layer"] == 0]
    if len({n["stream"] for n in layers}) != 1:
        raise ValueError("The one-layer worker requires one captured GPU stream")
    for node in layers:
        role = node["role"]
        if role in {"gate_splitk_init", "splitk_init"}:
            continue
        if role in GEMMS and role != "logits":
            nodes.extend(dict(entry, layer=node["layer"]) for entry in dense[f"{tokens}:{role}"])
        elif frame["phase"] == "P":
            nodes.append(workload_plan(node, tokens))
        else:
            nodes.append(dict(node))
    return nodes


def step_nodes(frame, dense, tokens, past, entry_ns):
    return [
        dict(node, modeled_ns=estimate(node, tokens, past) + entry_ns,
             service="explicit" if node["role"] in EXPLICIT else "aggregate")
        for node in forward_nodes(frame, dense, tokens)
    ]


def build_plan(prefill, decode, steps):
    frames = load(BENCHMARK / "profile_inputs.json")
    dense = load(BENCHMARK / "ir/dense_launches.json")
    entry_ns = load(BENCHMARK / "prediction_contract.json")["eager_node_ns"]
    shape = [(next(f for f in frames if f["phase"] == phase), tokens, past)
             for phase, tokens, past in [
                 ("P", prefill["m"], 0),
                 *(("D", 1, prefill["m"] + i) for i in range(steps)),
             ]]
    plan = []
    for frame, m, past in shape:
        nodes = step_nodes(frame, dense, m, past, entry_ns)
        case = prefill if frame["phase"] == "P" else decode
        projection, = [n for n in nodes if n["role"] == "qkv"]
        if projection["symbol"] != case["launch"]["symbol"]:
            raise ValueError("Layer plan selected a mismatched QKV launch")
        plan.append({"phase": "prefill" if frame["phase"] == "P" else "decode",
                     "m": m, "past": past, "stream_template": frame["key"], "nodes": nodes})
    return plan


def worker_input(prefill, decode, slots, plan):
    config = header(prefill) + hardware_line(prefill) + header(decode) + hardware_line(decode)
    config += f"{len(plan)}\n" + " ".join(map(str, slots)) + "\n"
    for step in plan:
        config += f"{step['past']} {len(step['nodes'])}\n"
        config += "".join(f"{n['role']} {n['modeled_ns']:.12g}\n" for n in step["nodes"])
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--routes", nargs="+", choices=("hbm", "staged", "direct"),
                        default=("hbm", "staged", "direct"))
    parser.add_argument("--device-credits", type=int, default=32)
    parser.add_argument("--replica-pages", type=int, default=12288)
    parser.add_argument("--sdk-root", type=Path, default=SDK)
    parser.add_argument("--systemc-root", type=Path, default=SYSTEMC)
    args = parser.parse_args()
    if args.decode_steps < 1 or args.device_credits < 1 or args.replica_pages < 1:
        parser.error("Decode steps, device credits and replica capacity must be positive")
    if len(set(args.routes)) != len(args.routes):
        parser.error("Routes must be unique")

    prefill, decode = captured_qkv(431, PREFILL_SYMBOL), captured_qkv(1, DECODE_SYMBOL)
    if sm_slots(prefill["launch"]) != 1 or sm_slots(decode["launch"]) != 1:
        raise ValueError("Both QKV launch configurations must be limited to one CTA per SM")
    plan = build_plan(prefill, decode, args.decode_steps)
    count = prefill["m"] + args.decode_steps
    # A controlled mapping with nonconsecutive slots in token order.
    slots = [(i % 2) * ceil(count / 2) + i // 2 for i in range(count)]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = build_worker(output, args.sdk_root, args.systemc_root)
    save(output / "inputs.json", {
        "prefill_qkv": prefill, "decode_qkv": decode, "steps": plan, "kv_slots": slots,
        "device_credits": args.device_credits, "replica_pages": args.replica_pages,
        "routes": args.routes, "gpu_hardware": HW,
        "scope": "layer 0, cold standalone Prefill, serial stream, local BF16 KV, only QKV weights routed",
        "assumptions": [
            "The captured shape is reused with an empty initial context; no earlier archived chunks are replayed.",
            "Other kernels use aggregate duration and do not queue exact transfers.",
            "Explicit Attention queues unique K/V bytes and models compute after these reads.",
            "The KV slot map is controlled input, independent of an online SGLang allocator.",
        ],
    })
    samples = run(binary, ("inspect",), header(decode))
    save_csv(output / "decode_addresses.csv", samples)
    count_checked = validate_addresses(decode, samples)
    text = worker_input(prefill, decode, slots, plan)
    all_rows = []
    for route in args.routes:
        run_root = output / route
        run_root.mkdir()
        rows = run(binary, ("layer", route, str(args.device_credits), str(args.replica_pages), str(run_root)), text)
        save_csv(run_root / "nodes.csv", rows)
        all_rows.extend(dict(route=route, **row) for row in rows)
    summary = []
    for route in args.routes:
        for index, step in enumerate(plan):
            group = [row for row in all_rows if row["route"] == route and int(row["step"]) == index]
            if [n["role"] for n in step["nodes"]] != [row["role"] for row in group]:
                raise ValueError("Worker did not return the complete layer graph")
            summary.append(dict(
                route=route, phase=step["phase"], step=index, m=step["m"], past=step["past"],
                layer_us=(float(group[-1]["end_ns"]) - float(group[0]["start_ns"])) / 1000,
                qkv_us=sum((float(r["end_ns"]) - float(r["start_ns"])) / 1000
                           for r in group if r["role"] == "qkv"),
                **{key: sum(int(r[key]) for r in group) for key in (
                    "weight_l2_hit_bytes", "hbf_pages", "hbm_replica_read", "lhb_read",
                    "logical_kv_read_bytes", "logical_kv_write_bytes",
                )},
            ))
    save_csv(output / "steps.csv", summary)
    save(output / "capture_reference.json", {
        "decode_qkv_address_samples_checked": count_checked,
        "prefill_qkv_isolated_kernel_ns": archived_kernel_ns(prefill),
        "decode_qkv_isolated_kernel_ns": archived_kernel_ns(decode),
        "cache_preparation": "unspecified",
    })


if __name__ == "__main__":
    main()
