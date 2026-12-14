"""Validate workloads before launching hisim. Times at the CLI are milliseconds."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math

from .forward import VOCAB
from .live import write_summary
from .hisim import FS, NO_DEADLINE, check


_samples=ContextVar("v5_batch_samples",default=None)


@contextmanager
def bind_samples(outputs, requests):
    # The scheduler can reorder survivors or admit a new prompt between steps.
    # Resolve the sampler vector in the exact order of this invocation.
    values=[]
    for req in requests:
        seq=outputs.get(req.rid)
        step=len(req.output_ids)
        check(seq is not None and step<len(seq),"missing recorded token for this request")
        values.append(seq[step])
    handle=_samples.set(values)
    try:
        yield
    finally:
        _samples.reset(handle)


def samples(width):
    values=_samples.get()
    check(values is not None and len(values)==width,"unexpected sampling order or width")
    _samples.set(None)
    return values


def prompt_rows(archive,n):
    """For synthetic workloads only. Explicit token sequences are never padded."""
    bucket=next(k for k in (512,1024,2048) if k>=min(n,2048))
    ids=json.loads((archive/f"t{bucket}/config/prompt.json").read_text())["tokens"]
    check(len(ids)>=bucket,"incomplete prompt archive")
    return (ids*math.ceil(n/len(ids)))[:n]


def workload(a, prompt, prefix):
    if a.requests_json:
        check(not (a.recorded_outputs or a.prompt_json), "use input_ids in the request list")
        data=json.loads(a.requests_json.read_text())
    else:
        data=[dict(id="v5-single",input_ids=prompt)]
    check(type(data) is list and len(data)>0,"expected a nonempty request list")
    specs=[]
    seen=set()
    for x in data:
        check(type(x) is dict and not x.keys()-{"id","arrival_ms","tokens","decode_steps","input_ids","output_ids"},
              "unknown request fields")
        rid=x.get("id")
        check(type(rid) is str and rid.strip() and rid not in seen, "duplicate or empty request id")
        seen.add(rid)
        arrival=x.get("arrival_ms",0)
        check(type(arrival) in (int,float) and 0<=arrival<NO_DEADLINE/(FS//1000),
              "arrival must be finite and nonnegative within the device clock")
        m=x.get("tokens",a.tokens)
        d=x.get("decode_steps",a.decode_steps)
        check(type(m) is int and (m in (512,1024,2048) or ((getattr(a,"batch_ir",None) or getattr(a,"adaptive_ir",False)) and 0<m<=(32768 if getattr(a,"chunk_size",0) else 2048))) and type(d) is int and
              0<=d<=32768-len(prefix)-m,"unsupported request shape")
        ids=x.get("input_ids")
        if ids is None:
            ids=prompt_rows(a.archive,m)
        check(isinstance(ids,list) and len(ids)==m and all(type(t) is int and 0<=t<VOCAB for t in ids),
              "bad input IDs")
        specs.append(dict(id=rid,arrival_ms=arrival,tokens=m,decode_steps=d,input_ids=ids))
        if "output_ids" in x:
            out=x["output_ids"]
            check(getattr(a,"batch_ir",None) and type(out) is list and len(out)==d+1 and
                  all(type(t) is int and 0<=t<VOCAB for t in out), "invalid batch replay tokens")
            specs[-1]["output_ids"]=out
    running=a.max_running_requests if a.max_running_requests is not None else min(4,len(specs))
    check(1<=running<=16,"max running requests must be in 1..16")
    return specs,min(running,len(specs))


async def generate(engine, specs, prefix):
    async def one(x):
        return await engine.async_generate(
            input_ids=prefix+x["input_ids"],rid=x["id"],
            sampling_params={"max_new_tokens":x["decode_steps"]+1,"ignore_eos":True,"temperature":0,
                "custom_params":{"simulation":{"total_request":len(specs),"created_time_ms":x["arrival_ms"]}}})
    return await asyncio.gather(*(one(x) for x in specs))


def collect(out, settings, responses, stats, wall):
    load=lambda name: json.loads((out/name).read_text())
    logs=lambda name: [json.loads(t) for t in (out/name).read_text().splitlines()]
    specs=settings["requests"]
    aggregate=load("metrics.json")
    metrics=aggregate["v5"]
    result=load("device/result.json")
    by_id={x["rid"]:x for x in stats}
    retire=logs("retirements.jsonl")
    bindings=logs("bindings.jsonl")
    count=sum(1+x["decode_steps"] for x in specs)
    check(len(stats)==len(specs)==len(by_id)==aggregate["completed"]==len(retire) and
          len(bindings)==metrics["forwards"] and sum(b.get("emits_token",True) for b in bindings)==count and metrics["retired"] and
          not retire[-1]["live_slots"] and result["final_fs"]==metrics["final_fs"] and
          len(result["steps"])==metrics["steps"],"incomplete scheduler receipt")
    if settings.get("batch_ir"):
        from .import_batch import width_label
        check(load("device/config.json")["batch_sha256"]==settings["batch_sha256"] and
              (settings.get("continuous") or result["steps"][0]["lowering"]==width_label(len(specs))) and
              all(s["lowering"]==width_label(len(s["requests"]))
                  for s in result["steps"]), "missing captured batch")
    origin=min(x["arrival_ms"] for x in specs)
    summary=[]
    for x,resp in zip(specs,responses,strict=True):
        rid=x["id"]
        info=by_id[rid]
        parts=[b for b in bindings if b["request_id"]==rid]
        entries=[b for b in parts if b.get("emits_token",True)]
        ids=resp["output_ids"]
        prefix=len(settings["prefix_ids"])
        check(resp["meta_info"]["id"]==rid and len(ids)==len(entries)==1+x["decode_steps"]==len(info["gen_token_latencies"]) and
              ids==x.get("output_ids",settings.get("output_ids",[1]*len(ids))) and
              resp["meta_info"]["cached_tokens"]==prefix and
              info["input_length"]==x["tokens"]+prefix,"unexpected scheduler output")
        arrival=round(x["arrival_ms"]*1e12)
        previous=arrival
        j=consumed=0
        for b in parts:
            step=result["steps"][b["batch"]]
            row=b["input_ids"]
            check(b["step"]==j and b["past"]==prefix+consumed+max(0,j-1) and
                  row==([ids[j-1]] if j else x["input_ids"][consumed:consumed+len(row)]) and
                  previous<=b["start_fs"]==step["start_fs"]<b["end_fs"]==step["end_fs"],
                  "token/clock handoff failed")
            if not j:
                consumed+=len(row)
            emit=(consumed==x["tokens"])
            check(emit==b.get("emits_token",True),"invalid intermediate sample")
            j+=int(emit)
            previous=b["end_fs"]
        check(abs(round((info["last_event_time"]+origin/1000)*FS)-previous)<=
              max(2,math.ceil(math.ulp(previous/FS)*FS)*3) and
              [q["end_fs"] for q in retire if q["rid"]==rid]==[previous],"request completion mismatch")
        summary.append(dict(id=rid,arrival_ms=x["arrival_ms"],prefill_chunks=sum(b["step"]==0 for b in parts),queue_ms=(parts[0]["start_fs"]-arrival)/1e12,
                            ttft_ms=(entries[0]["end_fs"]-arrival)/1e12,latency_ms=(previous-arrival)/1e12,
                            decode_ms=[(b["end_fs"]-p["end_fs"])/1e12 for p,b in zip(entries,entries[1:])]))
    (out/"request.json").write_text(json.dumps(dict(requests=summary,responses=responses,stats=stats, **write_summary(result,metrics),
        admission=settings.get("admission"),capacity_deferrals=metrics.get("capacity_deferrals"),
        peak_live_kv_slots=metrics.get("peak_live_kv_slots"),
        kernel_policy=settings["kernel_policy"],batch_lowering=load("device/config.json")["batch_lowering"],generate_wall_s=wall,
        device_busy_ms=sum(x["duration_fs"] for x in result["steps"])/1e12,
        final_clock_ms=result["final_fs"]/1e12),default=float,indent=2)+"\n")
    print("v5 workload complete",metrics,flush=True)
