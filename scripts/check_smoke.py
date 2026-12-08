"""Check a completed v4 three-route smoke run."""

import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path


def require(value, message):
    if not value:
        raise SystemExit(message)


def load(path):
    return json.loads(path.read_text())


def check(output, route):
    case = output / route
    epoch = case / "hybrid-whitebox/epoch-0"
    stats = load(case / "request.json")["stats"]
    profile = load(case / "hybrid_v4_profile.json")
    mem = load(epoch / "memory_usage.json")
    steps = [json.loads(line) for line in (case / "hybrid_whitebox_batches.jsonl").read_text().splitlines()]
    require(len(stats) == 1 and len(steps) == 2, f"{route}: a full smoke request did not finish")
    require([(x["phase"], x["m"], x["past"], x["route"]) for x in steps] ==
            [("prefill", 8, 1, route), ("decode", 1, 9, route)], f"{route}: request history differs")
    require(steps[0]["end_fs"] == steps[1]["start_fs"], f"{route}: discontinuous device clock")
    require(all(x["end_fs"] > x["start_fs"] and x["native_nodes"] > 0 for x in steps),
            f"{route}: empty native execution")
    expected = 0 if route == "hbm" else 36
    require([x["hbf_pages"] for x in steps] == [expected, 0], f"{route}: unexpected SDK page count")
    if expected:
        with (epoch / "sdk_pages.csv").open() as stream:
            events = Counter((r["event"], r["request_id"], r["page"], r["bytes"]) for r in csv.DictReader(stream))
        accepts = {(req, page, n): count for (event, req, page, n), count in events.items() if event == "sdk_accept"}
        completions = {(req, page, n): count for (event, req, page, n), count in events.items() if event == "sdk_complete"}
        require(accepts == completions and len(accepts) == expected and
                all(count == 1 and addr[2] == "4096" for addr, count in accepts.items()), f"{route}: SDK ledger differs")
    port = mem["effective_gpu_return"]
    require(mem["device_only"] and mem["fast_hbm_service_grants"] > 0, f"{route}: wrong device or HBM model")
    require((port["gbps"], port["propagation_fs"], port["max_in_flight"], port["source"]) ==
            (2800, 10_000_000, 128, "read-ports"), f"{route}: GPU Return configuration differs")
    require(mem["gpu_l2_slice_mapping"] == "xor" and mem["gpu_l2_slice_return"] and
            isclose(mem["effective_l2_lookup_ns"], 193.84100198412696) and
            mem["effective_l2_return_gbps"] == 5760, f"{route}: L2 configuration differs")
    if route == "staged":
        require(mem["peak_replica_bytes"] > 0 and mem["peak_rx_bytes"] > 0, "Staged used no replica or RX")
    if route == "direct":
        require(mem["peak_lhb_bytes"] > 0 and mem["peak_replica_bytes"] == 0, "Direct used the wrong buffer")
    with (epoch / "gpu_cta.csv").open() as stream:
        layers = {int(r["layer"]) for r in csv.DictReader(stream)
                  if r["event"] == "cta_attn_front_ready" and r["role"] == "decode_attention_tiles"}
    require(layers == set(range(36)), f"{route}: Decode Attention did not use R2 at every layer")
    return {
        "route": route,
        "worker_sha256": profile["worker_sha256"],
        "nodes": [x["native_nodes"] for x in steps],
        "steps_ms": [(x["end_fs"] - x["start_fs"]) / 1e12 for x in steps],
        "sdk_prefill_pages": expected,
        "decode_r2_layers": len(layers),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = [check(args.output, route) for route in ("hbm", "staged", "direct")]
    require(len({row["worker_sha256"] for row in summary}) == 1, "The routes used different Workers")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
