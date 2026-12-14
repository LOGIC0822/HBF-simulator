"""Drive Qwen3 requests through the hisim engine and a persistent v5 worker."""
import argparse
import json
import os
import time
from pathlib import Path

from .hisim import FS, check
from .live import read_placement, write_summary
from .hardware import add_hardware_args, from_args


def scheduler_capacity(tokens, outputs):
    # 固定版本的 tp_worker 给请求长度留 1 个槽，再给输入预留 5 个。
    # 输入必须严格小于上限，生成预算还需在总长度外保留 2 个槽。
    return max(2048, tokens + 7, tokens + outputs + 2)


def batch_headroom(running, has_prefix):
    # page_size=1。无前缀时 hisim 对每个请求先扣一页，并要求余量严格
    # 大于 IGNORE_EOS_RESERVE_TOKENS * bs。输入长度限制仍需至少七个槽。
    return 7 if has_prefix else max(7,2*running+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "worker", "archive", "compiler", "plans", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--layers", type=int, choices=range(1, 37), default=36)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--placement", type=Path, help="Same object-to-path JSON as v5ir.live")
    add_hardware_args(parser)
    parser.add_argument("--prefix-json", type=Path, help="cached token IDs preceding the --tokens new inputs")
    parser.add_argument("--dirty-ways", type=int, choices=range(16), default=0)
    parser.add_argument("--stack-layout", choices=("cta", "sm"), default="cta")
    parser.add_argument("--prompt-json", type=Path)
    parser.add_argument("--recorded-outputs", action="store_true",
                        help="Use archived output IDs at the dummy sampler for matched-input comparisons")
    parser.add_argument("--requests-json",type=Path,help="List of requests with id, tokens, decode_steps, arrival_ms and optional input_ids and per-request output_ids")
    parser.add_argument("--workspace-mib",type=int,
                        help="Reserve a fixed GPU workspace before KV admission (default: conservative shape bound)")
    parser.add_argument("--max-running-requests",type=int,help="Maximum live sequences, default up to 4")
    parser.add_argument("--kernel-policy",choices=("serial","intra","inter","both","dag"),default="serial",
                        help="Use dag for dynamic stream/data dependencies, or the fixed grouping controls")
    parser.add_argument("--kernel-streams",type=Path,
                        help="Optional per-phase layer stream and event rules for --kernel-policy dag")
    parser.add_argument("--batch-ir",type=Path,
                        help="Use shape-matched SGLang kernels for matched Prefill batches and variable-length Decode")
    parser.add_argument("--adaptive-ir", action="store_true",
                        help="Specialize captured row templates for up to 2048 input rows (estimated dispatch)")
    parser.add_argument("--mixed-chunk", action="store_true",
                        help="Allow hisim to append a running Decode to a new Prefill (implies --adaptive-ir)")
    parser.add_argument("--chunk-size",type=int,help="hisim chunked Prefill budget in rows, up to 2048")
    a = parser.parse_args()
    if a.chunk_size is not None and not 1<=a.chunk_size<=2048:
        parser.error("--chunk-size must be in 1..2048")
    a.chunk_size=a.chunk_size or (2048 if a.mixed_chunk else 0)
    if a.mixed_chunk and not a.batch_ir:
        parser.error("--mixed-chunk requires --batch-ir and --requests-json")
    a.adaptive_ir |= bool(a.chunk_size)
    if not (0<a.tokens<=(32768 if a.chunk_size else 2048)) or (a.tokens not in (512,1024,2048) and
                                    (not a.adaptive_ir or a.recorded_outputs)):
        parser.error("use --adaptive-ir for lengths up to 2048, --chunk-size for longer inputs, without --recorded-outputs")
    if a.batch_ir and not a.requests_json:
        parser.error("--batch-ir requires --requests-json")
    batched=bool(a.workspace_mib is not None or a.adaptive_ir or a.requests_json or a.kernel_policy!="serial" or a.max_running_requests is not None)
    count = a.decode_steps + 1
    prefix = json.loads(a.prefix_json.read_text()) if a.prefix_json else []
    if isinstance(prefix,dict):
        prefix=prefix["tokens"]
    check(isinstance(prefix,list) and (prefix or not a.prefix_json)
          and all(type(x) is int and 0<=x<151936 for x in prefix), "invalid prefix tokens")
    hw=from_args(a)
    if not 1 <= count <= 32769 - a.tokens - len(prefix):
        parser.error("invalid decode or capacity budget")
    if (a.prompt_json or prefix) and a.recorded_outputs:
        parser.error("recorded outputs require the matching archived prompt")
    ar = a.archive / f"t{next(n for n in (512,1024,2048) if n>=min(2048,a.tokens))}"
    prompt = json.loads((a.prompt_json or ar / "config/prompt.json").read_text())
    if isinstance(prompt, dict):
        prompt = prompt["tokens"]
    if not a.prompt_json:
        from .workload import prompt_rows
        prompt = prompt_rows(a.archive,a.tokens)
    check(len(prompt) == a.tokens and all(type(i) is int and 0 <= i < 151936 for i in prompt),
          "invalid prompt")
    settings = dict(mode="v5", tokens=a.tokens, decode_steps=a.decode_steps, layers=a.layers,
                    placement=read_placement(a.placement) if a.placement else {},
                    prefix_ids=prefix, hardware=hw, dirty_ways=a.dirty_ways, stack_layout=a.stack_layout)
    if a.kernel_streams:
        if a.kernel_policy!="dag":
            parser.error("--kernel-streams requires --kernel-policy dag")
        from .dependencies import validate_streams
        settings["kernel_streams"]=validate_streams(json.loads(a.kernel_streams.read_text()))
    for k in ("worker", "archive", "compiler", "plans"):
        settings[k] = str(getattr(a, k).resolve(strict=True))
    if a.recorded_outputs:
        records = (ar / "gpu/measure-attention/requests.jsonl").read_text().splitlines()
        settings["output_ids"] = json.loads(records[0])["output_ids"][:count]
        check(len(settings["output_ids"]) == count, "archived output tokens exhausted")
    capacity = scheduler_capacity(a.tokens+len(prefix), count)
    running,prefill=1,a.tokens
    if batched:
        from .workload import workload, generate, collect
        specs,running=workload(a,prompt,prefix)
        if a.adaptive_ir:
            check(a.batch_ir or len(specs)==1,"adaptive multi-request runs require --batch-ir")
            settings.update(adaptive=True,mixed_chunk=a.mixed_chunk,chunk_size=a.chunk_size)
            if a.mixed_chunk:
                check(a.chunk_size>=running,"mixed budget must fit one row per running request")
        if a.batch_ir:
            from .import_batch import validate_workload
            from .runtime import sha
            settings["continuous"]=validate_workload(a.batch_ir,specs,running,adaptive=a.adaptive_ir,chunk_size=a.chunk_size)
            forced={x["id"]:x["output_ids"] for x in specs if "output_ids" in x}
            if forced:
                check(len(forced)==len(specs),"provide output_ids for every request or none")
                settings["batch_outputs"]=forced
            settings.update(batch_ir=str(a.batch_ir.resolve()),batch_sha256=sha(a.batch_ir/"batch.json"))
        prefill=sum(sorted((x["tokens"] for x in specs),reverse=True)[:running])
        # 未切块时 hisim 用 >= 判断后续请求是否达到输入上限。
        if running>1:
            prefill+=1
        live=sum(sorted((x["tokens"]+x["decode_steps"]+1 for x in specs),reverse=True)[:running])
        capacity=max(scheduler_capacity(x["tokens"]+len(prefix),x["decode_steps"]+1) for x in specs)
        capacity=max(capacity,live+len(prefix)+batch_headroom(running,bool(prefix)))
        slots=capacity-len(prefix) if len(specs)>1 else live-1
        settings.update(requests=specs,max_running=running,kernel_policy=a.kernel_policy,kv_capacity=slots)
        from .admission import prepare
        settings["admission"]=prepare(settings,a.workspace_mib)
        settings["kv_capacity"]=settings["admission"]["device_slots"]
    elif hw["hybrid"]["kv_writeback"]!="off":
        # 串行写入也要在启动 hisim 前核对 SDK 容量，保留单请求的回执格式。
        from .admission import prepare
        single=dict(id="v5-single",tokens=a.tokens,decode_steps=a.decode_steps)
        settings["admission"]=prepare(dict(settings,requests=[single],max_running=1,
                                           kv_capacity=a.tokens+a.decode_steps),None)
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # hisim 构造基础预测器时需要一个表。每一步计时都由 v5 返回。
    empty = out / "empty.json"
    empty.write_text("{}\n")
    cfg = out / "simulator.json"
    cfg.write_text(json.dumps({
        "platform": {"accelerator": {"name": "v5_single_gpu", "vendor": "nvidia",
                     "hbm_capacity_gb": hw["hbm"]["capacity_B"]/1e9,
                     "hbm_bandwidth_gb": hw["hbm"]["bandwidth_GBs"], "inter_node_bandwidth_gb": 25,
                     "intra_node_bandwidth_gb": 32, "tflops": hw["gpu"]["sms"]*hw["gpu"]["clock_hz"]*hw["gpu"]["tensor_flops"]/1e12},
                     "num_device_per_node": 1, "disk_read_bandwidth_gb": 8,
                     "memory_read_bandwidth_gb": 64, "memory_write_bandwidth_gb": 64},
        "scheduler": {"ignore_cpu_overhead": True},
        "predictor": {"name": "replay", "database_path": str(empty)},
        "hybrid_read": settings,
    }, indent=2) + "\n")
    os.environ.update(SGLANG_SIMULATOR_CONFIG_PATH=str(cfg), SGLANG_SIMULATOR_OUTPUT_DIR=str(out),
                      SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE", SGLANG_USE_CPU_ENGINE="1",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      XDG_CACHE_HOME=str(out / "cache"), FLASHINFER_WORKSPACE_BASE=str(out / "flashinfer"),
                      HF_HOME=str(out / "hf"))
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    server = ServerArgs(
        model_path=str(a.model.resolve(strict=True)), load_format="dummy", dtype="bfloat16", device="cpu",
        skip_tokenizer_init=True, context_length=capacity, max_total_tokens=capacity,
        max_running_requests=running, max_prefill_tokens=prefill, page_size=1,
        chunked_prefill_size=a.chunk_size or -1, enable_mixed_chunk=a.mixed_chunk,
        disable_cuda_graph=True, disable_radix_cache=not prefix, disable_overlap_schedule=True,
        watchdog_timeout=10800.0,
    )
    runner = SGLangBenchmarkRunner(server, output_dir=str(out))
    try:
        engine = runner.engine
        engine.start_profile()
        if batched:
            started=time.monotonic()
            responses=engine.loop.run_until_complete(generate(engine,specs,prefix))
            elapsed=time.monotonic()-started
            engine.start_profile()
            collect(out,settings,responses,runner.get_request_stats(),elapsed)
            return
        params = {"max_new_tokens": count, "ignore_eos": True, "temperature": 0,
                  "custom_params": {"simulation": {"total_request": 1, "created_time": 0}}}
        started = time.monotonic()
        response = engine.generate(input_ids=prefix+prompt, sampling_params=params, rid="v5-single")
        elapsed = time.monotonic() - started
        engine.start_profile()
        stats = runner.get_request_stats()
        check(len(stats) == 1 and stats[0]["rid"] == "v5-single", "missing hisim request")
        meta=response["meta_info"]
        check(meta["cached_tokens"]==len(prefix) and meta["prompt_tokens"]==len(prefix)+len(prompt)
              and stats[0]["input_length"]==len(prefix)+len(prompt), "prefix hit or input length mismatch")
        result = json.loads((out / "device/result.json").read_text())
        stamp = json.loads((out / "metrics.json").read_text())["v5"]
        check(stamp["retired"] and stamp["steps"] == len(result["steps"]) == count
              and stamp["final_fs"] == result["final_fs"], "v5 did not finish and retire the request")
        tokens = response["output_ids"]
        check(len(tokens) == count and (not a.recorded_outputs or tokens == settings["output_ids"]),
              "hisim emitted unexpected IDs")
        check(len(stats[0]["gen_token_latencies"]) == count, "missing forward timings")
        previous = 0
        for j, (step, dt) in enumerate(zip(result["steps"], stats[0]["gen_token_latencies"], strict=True)):
            data = json.loads((out / "device" / f"step{j}.json").read_text())
            check(data["input_ids"] == (prompt if j == 0 else [tokens[j-1]]), "token handoff mismatch")
            check(step["start_fs"] == previous and abs(round(dt * FS) - step["end_fs"] + previous) <= 1,
                  "hisim duration differs from v5 completion")
            previous = step["end_fs"]
        check(abs(round(stats[0]["last_event_time"] * FS) - previous) <= 1, "hisim final clock mismatch")
        (out / "request.json").write_text(json.dumps(dict(
            response=response, stats=stats, **write_summary(result,stamp), generate_wall_s=elapsed, device_ms=previous / 1e12,
            admission=settings.get("admission"),
            sampler="recorded" if a.recorded_outputs else "dummy"), default=float, indent=2) + "\n")
        print("v5 single request complete", stamp, flush=True)
    finally:
        runner.shutdown()


if __name__ == "__main__":
    main()

