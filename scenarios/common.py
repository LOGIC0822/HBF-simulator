"""Run isolated workers and keep timing, commands and hashes with each case."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("HBF_BUILD_DIR", ROOT / "build"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def execute(folder, argv, *, env=None, inputs=(), outputs=(), timeout=900):
    folder.mkdir(parents=True, exist_ok=True)
    timing = folder / "time.txt"
    stdout, stderr = folder / "stdout.log", folder / "stderr.log"
    argv = list(map(str, argv))
    command = ["/usr/bin/time", "-v", "-o", str(timing), *argv]
    overrides = env or {}
    start = time.monotonic()
    with stdout.open("wb") as output, stderr.open("wb") as errors:
        proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **overrides},
                                stdout=output, stderr=errors, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            processes = subprocess.run(["ps", "-o", "pid,ppid,pgid,stat,wchan:32,rss,args",
                                        "--group", str(proc.pid)],
                                       text=True, capture_output=True, timeout=5)
            (folder / "wait_state.txt").write_text(processes.stdout + processes.stderr)
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = 124
    elapsed = time.monotonic() - start
    memory = re.search(r"Maximum resident set size \(kbytes\): (\d+)", timing.read_text())
    engine = re.search(r"^sim_only_us=(\d+)$", stderr.read_text(), re.M)
    record = dict(argv=argv, timed_argv=command, cwd=str(ROOT), environment=overrides,
                  exit_code=code, total_wall_s=elapsed, timeout_s=timeout,
                  sim_only_s=int(engine[1]) / 1e6 if engine else None,
                  peak_rss_mb=int(memory[1]) / 1024 if memory else None,
                  input_sha256={str(path): digest(path) for path in inputs},
                  output_sha256={str(path): digest(path) for path in (*outputs, stdout, stderr, timing)
                                 if path.is_file()})
    write_json(folder / "record.json", record)
    if code:
        raise RuntimeError(f"{argv[0]} exited {code}. See {stderr} and {timing}")
    return record
