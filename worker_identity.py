"""Pair a worker with the replay source, protocol adapter and linked libraries."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_WORKSPACE = Path("/home/ms-admin/workspace/xinhaozhao/ali")


def configured_path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def results_root():
    workspace = configured_path("HBF_WORKSPACE_ROOT", DEFAULT_WORKSPACE)
    return configured_path("HBF_RESULTS_ROOT", workspace / "results")


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inputs(chain, target, allocator=None):
    results = results_root()
    workspace = configured_path("HBF_WORKSPACE_ROOT", DEFAULT_WORKSPACE)
    systemc = configured_path("HBF_SYSTEMC_ROOT", os.environ.get(
        "SYSTEMC_ROOT", results / "qwen3-attention-physical-l2-20261130/deps/systemc-install"))
    sdk = configured_path("HBF_SDK_ROOT", workspace / "sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830")
    adapter = chain / "gpu_simulator/longbench/model_session.py"
    if 'expected = ["READY", version, "2"]' not in adapter.read_text():
        raise ValueError(f"Protocol adapter at {adapter} requires prepare_v3.sh")
    files = {
        ROOT / "build.sh", ROOT / "v3-runtime.patch", adapter,
        chain / "gpu_simulator/references.py", chain / "gpu_simulator/longbench/read_options.py",
        *ROOT.glob("src/*.cpp"), *ROOT.glob("src/*.hpp"),
        ROOT / "src/experiments/gpu_l2_tags.hpp",
        *chain.glob("native/*.hpp"), *chain.glob("gpu_simulator/longbench/*.hpp"),
        *chain.glob("gpu_simulator/gemm/*.hpp"),
        sdk / "lib/libssn_hbf.a", systemc / "lib/libsystemc.so",
        *(path for path in (sdk / "include").rglob("*") if path.is_file()),
        *(path for path in (systemc / "include").rglob("*") if path.is_file()),
    }
    if allocator:
        files.add(Path(allocator))
    return {str(path): checksum(path) for path in sorted(files)}


def identity_path(worker):
    return worker.with_name(worker.name + ".inputs.json")


def check_worker(worker, chain):
    manifest = identity_path(worker)
    try:
        identity = json.loads(manifest.read_text())
        if identity["target"] != worker.name or identity["worker_sha256"] != checksum(worker):
            raise ValueError("worker executable differs from its build manifest")
        actual = inputs(chain, worker.name, identity.get("allocator"))
        expected = identity["inputs"]
        changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
        if changed:
            raise ValueError(f"build inputs changed: {', '.join(changed[:3])}")
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Cannot use {worker}: {error}. Rebuild with the current HBF configuration.") from error
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "publish", "check", "allocator"))
    parser.add_argument("chain", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("temporary", nargs="?", type=Path)
    parser.add_argument("snapshot", nargs="?", type=Path)
    parser.add_argument("--allocator", default="")
    args = parser.parse_args()
    try:
        if args.action == "allocator":
            identity = check_worker(args.worker, args.chain)
            print(identity.get("allocator") or "")
        elif args.action == "check":
            check_worker(args.worker, args.chain)
        elif args.action == "snapshot":
            inputs_snapshot = {"allocator": args.allocator, "inputs": inputs(args.chain, args.worker.name, args.allocator)}
            args.temporary.write_text(json.dumps(inputs_snapshot))
        else:
            identity = json.loads(args.snapshot.read_text())
            if identity["inputs"] != inputs(args.chain, args.worker.name, identity["allocator"]):
                raise ValueError("Build inputs changed while the worker was compiling")
            identity.update(target=args.worker.name, worker_sha256=checksum(args.temporary))
            args.snapshot.write_text(json.dumps(identity, indent=2) + "\n")
            directory = os.open(args.worker.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(directory, fcntl.LOCK_EX)
                args.temporary.replace(args.worker)
                args.snapshot.replace(identity_path(args.worker))
            finally:
                os.close(directory)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
