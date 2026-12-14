"""Compare the in-process SGLang/hisim result to a separate explicit-slot v5 replay."""
import argparse
import json
from pathlib import Path

from verify_forward import coverage, rows, load, memory_layout
from v5ir.hisim import FS


def verify(run, offline, archive):
    front = load(run / "request.json")
    signal = [json.loads(line) for line in (run / "bindings.jsonl").read_text().splitlines()]
    iterations = [json.loads(line) for line in (run / "iteration.jsonl").read_text().splitlines()]
    stats, = front["stats"]
    complete = load(run / "metrics.json")
    assert complete["num_requests"] == complete["completed"] == 1
    metrics = complete["v5"]
    d = run / "device"
    cfg, result = load(d / "config.json"), load(d / "result.json")
    obj = load(d / "allocations.json")
    ref = load(archive / f't{cfg["tokens"]}' / "captured.json")
    settings = load(run / "simulator.json")["hybrid_read"]
    assert settings["mode"] == "v5" and settings["layers"] == cfg["layers"]
    assert cfg["placement"] == settings["placement"]
    prefix = cfg["prefix"]
    assert len(settings.get("prefix_ids", [])) == prefix
    if "memory" in cfg:
        assert settings["hardware"] == cfg["hardware"]
        memory_layout(d, cfg, result, obj)
        for name in ("memory.json", "capacity.csv"):
            assert (d / name).read_bytes() == (offline / name).read_bytes(), name
    else:
        assert cfg["capacity_B"] == settings["capacity_mib"] << 20
    assert cfg.get("dirty_ways", 0) == settings["dirty_ways"] and cfg["stack_layout"] == settings["stack_layout"]
    assert set(obj[k]["placement"] for k in obj) <= {"local", "direct", "staged"}
    for name in ("config.json", "plan.txt", "timeline.csv", "summary.csv", "allocations.json", "events.csv"):
        assert (d / name).read_bytes() == (offline / name).read_bytes(), name
    reference = load(offline / "result.json")
    assert reference["final_fs"] == result["final_fs"] and reference["arena_B"] == result["arena_B"]
    count = cfg["max_decode"] + 1
    times, data = rows(d / "timeline.csv"), rows(d / "summary.csv")
    assert len(times) == len(data) == reference["operations"] == result["operations"]
    outputs = front["response"]["output_ids"]
    assert len(outputs) == len(signal) == len(iterations) == len(result["steps"]) == count
    assert len(stats["gen_token_latencies"]) == count == stats["output_length"]
    assert stats["input_length"] == cfg["tokens"] + prefix and stats["created_time"] == stats["queue_end"] == 0
    assert metrics["steps"] == count and metrics["retired"] and metrics["request_id"] == stats["rid"]
    assert front["response"]["meta_info"]["num_retractions"] == 0
    assert front["response"]["meta_info"].get("cached_tokens", 0) == prefix
    if prefix:
        assert metrics["prefix_tokens"] == prefix
        assert signal[0]["prefix_slots"] == list(range(1, prefix+1))
    assert not settings.get("output_ids") or settings["output_ids"] == outputs
    clock = offset = dirty = resident = pages = 0
    persistent, slots, samples = {}, [], []
    for j, (step, binding, it, dt) in enumerate(zip(result["steps"], signal, iterations,
                                                   stats["gen_token_latencies"], strict=True)):
        record = load(d / f"step{j}.json")
        other = load(offline / f"step{j}.json")
        for key in ("wall_s", "worker_wait_s"):
            other.pop(key)
        assert all(record[k] == value for k, value in other.items()), j
        assert all(record[k] == value for k, value in step.items())
        coverage(cfg, record, obj, ref, persistent, slots)
        phase = "prefill" if not j else "decode"
        m = 1 if j else cfg["tokens"]
        assert binding["request_id"] == stats["rid"] and binding["step"] == j
        assert binding["phase"] == step["phase"] == phase
        assert binding["past"] == step["context"] - m
        assert binding["input_ids"] == record["input_ids"] and len(binding["input_ids"]) == m
        if j:
            assert record["input_ids"] == outputs[j-1:j]
        assert binding["device_slots"] == record["kv_slots"] == [x-prefix-1 for x in binding["scheduler_slots"]]
        assert binding["plan_sha256"] == step["plan_sha256"]
        assert binding["start_fs"] == step["start_fs"] == clock
        assert abs(round(binding["scheduler_start_s"]*FS) - clock) <= 1
        assert it["requests"] == [[m, step["context"] if j else prefix]]
        assert it["cpu_overhead"] == it["l2_load_latency"] == 0
        duration = step["end_fs"] - step["start_fs"]
        assert abs(round(dt*FS) - duration) <= 1 and abs(round(it["forward_latency"]*FS) - duration) <= 1
        assert step["first"] == offset and step["operations"] == len(record["launches"]) == binding["operations"]
        start = offset
        for op in record["launches"]:
            t = times[offset]
            x = {k: int(v) for k, v in data[offset].items()}
            assert int(t["pass"]) == x["pass"] == offset and t["kernel"] == op["kernel"]
            assert int(t["start_fs"]) == clock and int(t["initial_resident_B"]) == resident
            assert clock+x["elapsed_fs"] == int(t["finish_fs"]) <= int(t["drained_fs"]) == clock+x["drained_fs"]
            assert all(x[k] == v for k, v in op["expected"].items())
            if op["role"] == "kv_store":
                assert obj[op["views"]["I"][0]]["data"] == record["kv_slots"]
            assert dirty+x["l2_new_dirty_B"] == x["l2_dirty_B"]+x["l2_writeback_B"]
            assert x["l2_writeback_B"] == x["hbm_write_B"]
            if settings["dirty_ways"]:
                assert 0 <= x["l2_early_writeback_B"] <= x["hbm_write_B"]
            else:
                assert x.get("l2_early_writeback_B", 0) == 0
            assert x["read_B"] == x["hit_B"]+x["merged_B"]+x["miss_B"]+x["sm_joined_B"]
            assert x["read_B"] == x["gpu_return_B"]+x["sm_joined_B"]
            assert x["miss_B"] == x["hbm_read_B"]+x["replica_read_B"]+x["lhb_read_B"]
            assert x["hbf_read_B"] == 4096*x["hbf_submitted"] == x["lhb_write_B"]+x["replica_write_B"]
            routes = {obj[b[0]]["placement"] for b in op["views"].values()}
            if "direct" not in routes:
                assert x["lhb_write_B"] == x["lhb_read_B"] == 0
            if "staged" not in routes:
                assert x["replica_read_B"] == x["replica_write_B"] == 0
            dirty, resident, clock = x["l2_dirty_B"], x["l2_resident_B"], int(t["drained_fs"])
            assert dirty <= resident <= cfg["hardware"]["l2"]["capacity_B"]
            offset += 1
        assert binding["end_fs"] == clock == step["end_fs"]
        assert step["l2_dirty_B"] == dirty
        for field in ("events","read_B","write_B","hbm_read_B","hbm_write_B","hbf_read_B","hbf_submitted",
                      "lhb_read_B","replica_read_B","replica_write_B"):
            assert step[field] == sum(int(x[field]) for x in data[start:offset])
        pages += step["hbf_submitted"]
        samples.append(dict(step=j, phase=phase, past=binding["past"], tokens=m,
                            operations=step["operations"], start_fs=step["start_fs"], end_fs=clock,
                            hisim_ms=dt*1000, standalone_ms=(other["end_fs"]-other["start_fs"])/1e12,
                            delta_fs=round(dt*FS)-(other["end_fs"]-other["start_fs"]),
                            hbm_read_B=step["hbm_read_B"]+step["replica_read_B"],
                            hbm_write_B=step["hbm_write_B"]+step["replica_write_B"],
                            replica_write_B=step["replica_write_B"], hbf_read_B=step["hbf_read_B"],
                            plan_sha256=step["plan_sha256"]))
    assert pages == metrics["hbf_pages"] and offset == len(times)
    assert metrics["final_fs"] == result["final_fs"] == clock
    assert abs(round(stats["last_event_time"]*FS)-clock) <= 1
    assert abs(round(complete["duration"]*FS)-clock) <= 1
    return samples


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "offline", "archive"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.run, a.offline, a.archive), indent=2))

