"""Paths to the frozen GPU inputs and helpers for replay output."""
import csv
import json
import os
from pathlib import Path
import subprocess

WORKSPACE = Path(os.environ.get("HBF_WORKSPACE_ROOT", Path.cwd())).expanduser().resolve()
RESULTS = Path(os.environ.get("HBF_REPLAY_INPUT_ROOT", WORKSPACE / "inputs")).expanduser().resolve()
NATIVE = Path(__file__).resolve().parents[2] / "src"
SDK = Path(os.environ.get("HBF_SDK_ROOT", WORKSPACE / "sdk")).resolve()
SYSTEMC = Path(os.environ.get("HBF_SYSTEMC_ROOT", os.environ.get("SYSTEMC_ROOT", WORKSPACE / "systemc"))).resolve()
R02 = RESULTS / "r02_whitebox_v2_1-20261126"
ONLINE = RESULTS / "hbf-cosim-v2-longbench-hbm-20261127"
EVIDENCE_ROOT = ONLINE / "evidence"
BENCHMARK = EVIDENCE_ROOT / "qwen3-longbench-whitebox-20261127"
PREV = EVIDENCE_ROOT / "qwen3-all-op-dag-e2e-20261126"
SOFT = EVIDENCE_ROOT / "qwen3-prefill-softmax-fidelity-20261126"


def resolve_results_path(path, directory):
    path = directory / path
    if not path.is_relative_to(RESULTS) and "results" in path.parts:
        # Older capture indexes store absolute paths. Use the same asset in the supplied input bundle.
        tail = path.parts[path.parts.index("results") + 1:]
        relocated = RESULTS.joinpath(*tail)
        if relocated.is_file():
            return relocated.resolve()
    return path.resolve()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def build_cpp(source, binary):
    binary = binary.resolve()
    if binary.exists():
        raise FileExistsError(binary)
    subprocess.run(
        ["c++", "-O3", "-std=c++17", str(source), "-o", str(binary)],
        check=True,
    )
    return binary
