"""Keep all layers' QKV/KV/Attention and layer zero's FFN for a v4 connection check."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Captured 36-layer Qwen3-8B workload")
    parser.add_argument("output", type=Path)
    parser.add_argument("--shape", default="512", help="Source Prefill/Decode shape in the capture")
    args = parser.parse_args()

    capture = json.loads(args.capture.read_text())
    fixture = {}
    for phase in ("prefill", "decode"):
        block = capture[phase][args.shape]
        attention = "prefill_attention" if phase == "prefill" else "decode_attention_tiles"
        core = {"qkv", "splitk_init:qkv", "kv_pack_k", "kv_pack_v", "kv_store",
                attention, "decode_attention_reduce"}
        for role in ("qkv", "kv_store", attention):
            layers = {node["layer"] for node in block["nodes"] if node["role"] == role}
            if layers != set(range(36)):
                parser.error(f"Expected all 36 layers for {phase} {role}")
        keep = [i for i, node in enumerate(block["nodes"]) if node["layer"] == 0 or node["role"] in core]
        fixture[phase] = {args.shape: {
            "nodes": [block["nodes"][i] for i in keep],
            "releases_ns": {step: [timeline[i] for i in keep]
                            for step, timeline in block["releases_ns"].items()},
        }}

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "capture.json").write_text(json.dumps(fixture) + "\n")
    for route in ("hbm", "staged", "direct"):
        options = {"readonly_prefixes": {"smoke": {"route": route, "tokens": 1}}}
        (args.output / f"{route}.json").write_text(json.dumps(options) + "\n")


if __name__ == "__main__":
    main()
