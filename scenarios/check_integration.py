"""Check that one captured route produces real, byte-identical SDK demand in both modes."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from common import digest, write_json
from moe import Case, evaluate


def check(out, archive):
    out.mkdir(parents=True)
    case = Case("zipf12", "decode", 1, "hbm_replace_hbf", 1, "staged", startup="cold")
    path = archive / "zipf12-decode.npy"
    bank = np.load(path, mmap_mode="r")
    rows = {}
    for cap in (4, 128):
        condition = replace(case, max_kib=cap)
        folder = out / f"cap-{cap}"
        row, _, _ = evaluate(condition, bank, folder, smoke=True, count=2)
        rows[cap] = row
    small, large = rows[4], rows[128]
    assert small["hbf_bytes"] == large["hbf_bytes"] > 0
    assert small["sdk_4kib"] == small["sdk_requests"] and not small["sdk_128kib"]
    assert large["sdk_128kib"] > 0 and large["sdk_requests"] < small["sdk_requests"]
    assert small["expert_cache_hit_ratio"] == large["expert_cache_hit_ratio"] > 0
    write_json(out / "gate.json", dict(decision="PASS", trace_sha256=digest(path), measured=rows))
    print(f"MoE integration: {small['hbf_bytes']} B in both modes, "
          f"{small['sdk_requests']} -> {large['sdk_requests']} SDK requests", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    check(args.out.resolve(), args.archive.resolve())
