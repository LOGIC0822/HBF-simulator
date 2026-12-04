#!/usr/bin/env bash
set -euo pipefail

work=$(cd "$(dirname "$0")" && pwd)
project="$work/../hbf-cosim-v3-latest"
verification="$project/verification/accuracy-optimization"
archive=/home/ms-admin/workspace/xinhaozhao/ali/results
out=$(realpath -m "${1:?Provide a new capture directory}")
mode=${2:?Provide timeline or counter}
[[ $mode == timeline || $mode == counter ]]
mkdir "$out"
mkdir -p "$out/config" "$out/gpu/final-$mode"

python3 - "$verification" "$out" "$mode" <<'PY'
import json
from pathlib import Path
import shutil
import sys

source, out = map(Path, sys.argv[1:3])
case, = [c for c in json.loads((source / "config/final.json").read_text()) if c["id"] == "t4096-d2"]
(out / "config/final.json").write_text(json.dumps([case], indent=2) + "\n")
shutil.copyfile(source / "config" / case["prompt"], out / "config" / case["prompt"])
driver = (source / "gpu_matrix.py").read_text()
original = "(6, 17, 24) if STAGE == \"final\""
assert driver.count(original) == 1
driver = driver.replace(original, "(1, 2, 3) if STAGE == \"final\"")
if sys.argv[3] == "timeline":
    before = "            start.record()"
    after = "            return result\n\n        setattr(EagerRunner, method, run)"
    assert driver.count(before) == driver.count(after) == 1
    driver = driver.replace(before, '''            if mark["rid"].endswith("-r1") and phase == "P" and step == 1:
                torch.cuda.cudart().cudaProfilerStart()
''' + before)
    driver = driver.replace(after, '''            if mark["rid"].endswith("-r5") and phase == "D" and step == mark["decode"]:
                torch.cuda.cudart().cudaProfilerStop()
''' + after)
(out / "gpu_matrix.py").write_text(driver)
PY

exec 9<"$verification/gpu/device-0.lock"
flock -xn 9
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/compute-before.csv"
test ! -s "$out/compute-before.csv"
args=(docker run --rm --pull never --gpus device=0 --network none --shm-size=4g --user 1000:1000
  --mount "type=bind,source=$project/hbf-cosim-v3,target=/src,readonly"
  --mount "type=bind,source=$out,target=/work"
  --mount "type=bind,source=$archive/hbf-hybrid-read-implementation-20261124/docker-pcie-r01/venv,target=/venv,readonly"
  --mount "type=bind,source=$archive/r02-whitebox-oproj-kernel-refine-20261126/cuda-compat/usr/local/cuda-13.0/compat,target=/compat,readonly"
  --mount type=bind,source=/home/ms-admin/data/models/Qwen3-8B,target=/model,readonly
  -e NVIDIA_DISABLE_REQUIRE=1 -e CUDA_MODULE_LOADING=LAZY -e CUDA_CACHE_DISABLE=1
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e PYTHONPATH=/src/python -e OMP_NUM_THREADS=2 -e TRITON_CACHE_DIR=/work/triton
  -e XDG_CACHE_HOME=/work/cache -e FLASHINFER_WORKSPACE_BASE=/work/flashinfer
  -e LD_LIBRARY_PATH=/compat:/venv/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda/lib64)
image=lmsysorg/sglang@sha256:42194170546745092e74cd5f81ad32a7c6e944c7111fe7bf13588152277ff356
if [[ $mode == timeline ]]; then
    args+=(--entrypoint /bin/bash "$image" -ec '
      target=/work/gpu/final-timeline/forward
      nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-flush-interval=500 --output="$target" \
        /venv/bin/python -B /work/gpu_matrix.py timeline final
      nsys export --type=sqlite --output="$target.sqlite" "$target.nsys-rep"
    ')
else
    args+=(--entrypoint /usr/local/cuda/bin/ncu "$image" --config-file off --target-processes all
      --replay-mode application --cache-control none --clock-control none --nvtx --nvtx-include 'regex:HBFCOMPONENT.*/'
      --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum --csv --page raw --print-units base
      --log-file /work/gpu/final-counter/counters.csv /venv/bin/python -B /work/gpu_matrix.py counter final)
fi
printf '%q ' "${args[@]}" > "$out/command.sh"
printf '\n' >> "$out/command.sh"
/usr/bin/time -f '%e %M' -o "$out/process.time" "${args[@]}" > "$out/run.log" 2>&1
