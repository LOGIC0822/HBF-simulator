"""Independent validation of full Forward and incremental multi-object placement.

Run with <result directory> <A100 archive> <frontend audit/launches.csv>.
Auxiliary operations are compared with the full GPU activity window separately.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, values):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def coverage(cfg, step, objects, snapshot, persistent,slots):
    n,j,p=cfg["tokens"],step["step"],cfg["prefix"]
    depth=cfg["layers"]
    nodes=[x for x in snapshot[step["phase"]][str(n)]["nodes"]
           if x["layer"] is None or x["layer"]<depth]
    cur=step.get("kv_slots",list(range(len(slots),n+j)))
    assert len(cur)==(1 if j else n)
    slots.extend(cur)
    assert len(set(slots))==len(slots) and min(slots)>=0 and max(slots)<n+cfg["max_decode"]
    indices=list(range(p))+([p+slot for slot in slots] if j else [])
    assert step["context"]==n+p+j
    assert len(nodes)==len(step["launches"])==step["operations"]
    assert sum(x["kind"]=="KERNEL" for x in nodes)==step["kernels"]
    by=defaultdict(dict)
    for m,x in zip(step["launches"],nodes,strict=True):
        assert (m["kind"],m["role"],m["layer"],m["captured_symbol"])==(
                x["kind"],x["role"],x["layer"],x["kernel"])
        if x["kind"]!="KERNEL":
            assert m["expected"]["write_B"]==x["bytes"]
        elif x["role"]!="norm1" or x["layer"]!=0:
            assert all(m["resources"][k]==x[k] for k in ("grid","block","registers","smem"))
        for name,base,size,version in m["views"].values():
            a=objects[name]
            assert version==a["version"] and size>0
            assert a["base"]<=base and base+size<=a["base"]+a["count"]*a["width"]
        by[x["layer"]][x["role"]]=m["views"]
    outer=by[None]
    assert by[0]["norm1"]["X"]==outer["embedding"]["Y"]
    assert outer["final_norm"]["X"]==by[depth-1]["down"]["C"]
    assert outer["final_norm"]["R"]==by[depth-1]["norm2"]["S"]
    if not j:
        assert outer["logit_gather"]["X"]==outer["final_norm"]["Y"]
    assert outer["logits"]["A"]==outer["final_norm" if j else "logit_gather"]["Y"]
    assert outer["logits"]["C"]==outer["logit_cast"]["X"]
    assert outer["logit_cast"]["Y"][2]==151936*4
    assert objects[outer["embedding"]["ids"][0]]["data"]==step["input_ids"]
    for k in range(depth):
        v=by[k]
        if k:
            assert v["norm1"]["X"]==by[k-1]["down"]["C"]
            assert v["norm1"]["R"]==by[k-1]["norm2"]["S"]
            assert v["norm2"]["R"]==v["norm1"]["S"]
        for op in ("oproj","qkv","gate_up","down"):
            w=v[op]["B"]
            assert w==persistent.setdefault((k,op),w)
            assert objects[w[0]]["placement"]==cfg["placement"].get(f"L{k}.{op}","local")
        att=v["decode_attention_tiles" if j else "prefill_attention"]
        count=p+(n+j if j else 0)
        assert objects[att["kv_indptr"][0]]["data"]==[0,count]
        assert objects[att["kv_indices"][0]]["data"]==(indices or [0])
        if slots!=list(range(n+j)):
            assert objects[v["kv_store"]["I"][0]]["data"]==cur
        for t in ("K","V"):
            dst=v["kv_store"][t+"B"]
            assert dst==persistent.setdefault((k,t),dst)
            assert objects[dst[0]]["placement"]=="local" and not objects[dst[0]]["external"]
            if j:
                live=att[t+"_Buffer"+("_live" if p else "")]
                assert live==[dst[0],dst[1],(max(slots)+1)*2048,dst[3]]
                assert v["decode_attention_reduce"]["Mid_O"]==att["Att_Out"]
                assert v["decode_attention_reduce"]["Mid_O_1"]==att["Att_Lse"]
            if p:
                key=att[t+"_Buffer"+("_prefix" if j else "")]
                assert key==persistent.setdefault((k,t+"prefix"),key)
                assert key[2]==p*2048 and objects[key[0]]["external"]
                assert objects[key[0]]["placement"]==cfg["placement"].get(f"L{k}.kv","local")
    assert len({v[0] for v in persistent.values()})==len(persistent)


def memory_layout(d, cfg, result, objects):
    """Check physical ranges at each forward, including address reuse between steps."""
    def size(x):
        return ((x["width"]*x["count"]+4095)//4096)*4096
    ordered=sorted(objects.values(),key=lambda x:x["id"])
    if "memory" not in cfg:
        prior=0
        for v in sorted(ordered,key=lambda x:x["base"]):
            assert prior<=v["base"] and v["base"]%4096==0
            prior=v["base"]+v["width"]*v["count"]
        assert prior<=result["arena_B"]<=cfg["arena_limit_B"]
        return
    ledger=load(d/"memory.json")
    steps=ledger.pop("steps")
    assert ledger==cfg["memory"] and len(steps)==len(result["steps"])
    assert [x["id"] for x in ordered]==list(range(1,1+len(ordered)))
    count=steps[0]["first_id"]-1
    fixed=ordered[:count]
    for mode in ("direct","staged"):
        assert sum(size(x) for x in fixed if x["placement"]==mode)==ledger[mode+"_source_B"]
    remote=ledger["direct_source_B"]+ledger["staged_source_B"]
    local=sum(size(x) for x in fixed if x["placement"]=="local")
    assert remote==ledger["hbf_source_B"] and local==ledger["persistent_hbm_B"]
    assert local==sum(ledger[k] for k in ("local_weight_B","local_prefix_B","online_kv_reserved_B"))
    assert ledger["lhb_capacity_B"]+ledger["rx_capacity_B"]<=ledger["sram_capacity_B"]
    total=ledger["hbm_capacity_B"]
    reserved=ledger["staged_reserved_B"]
    assert cfg["arena_limit_B"]==remote+total-reserved
    assert total==local+reserved+ledger["workspace_limit_B"]
    peak=0
    for j,z in enumerate(steps):
        assert z["step"]==j and z["first_id"]==count+1
        temp=ordered[count:z["last_id"]]
        assert temp and all(x["placement"]=="local" for x in temp)
        count=z["last_id"]
        launches=load(d/f"step{j}.json")["launches"]
        lifetime={}
        for k,op in enumerate(launches):
            for key,*_ in op["views"].values():
                ident=objects[key]["id"]
                assert ident<=len(fixed) or z["first_id"]<=ident<=z["last_id"]
                lifetime.setdefault(ident,[k,k])[1]=k
        prev=reused=0
        physical={}
        for obj in fixed+temp:
            a=obj["base"]
            if a in physical:
                prior=physical[a]
                assert ledger["workspace_layout"]=="layer_slots" and prior["id"]>=z["first_id"]
                assert size(prior)==size(obj) and not obj["external"] and not prior["external"]
                assert lifetime[prior["id"]][1]<lifetime[obj["id"]][0]
                reused+=size(obj)
            else:
                assert a==prev
                prev+=size(obj)
            physical[a]=obj
        assert reused==z.get("workspace_reused_B",0)
        assert prev-remote-local==z["workspace_B"]<=ledger["workspace_limit_B"]
        peak=max(peak,z["workspace_B"])
        assert peak==z["workspace_peak_B"]
        assert z["hbm_peak_B"]==local+reserved+peak==total-z["hbm_free_at_peak_B"]<=total
    assert count==len(ordered) and result["arena_B"]==remote+local+peak
    if cfg["worker_sha256"]:
        capacity=rows(d/"capacity.csv")
        assert len(capacity)==result["operations"]
        highest=[0]*4
        limits=[ledger["lhb_capacity_B"],reserved,ledger["rx_capacity_B"],
                cfg["hardware"]["hybrid"]["device_credits"]]
        prev=[0,0]
        for i,(c,s,t) in enumerate(zip(capacity,rows(d/"summary.csv"),rows(d/"timeline.csv"),strict=True)):
            assert int(c["pass"])==i and c["kernel"]==t["kernel"]
            seen=[int(c[k]) for k in ("peak_lhb_B","peak_replica_B","peak_rx_B","peak_device_reads")]
            assert all(old<=value<=limit for old,value,limit in zip(highest,seen,limits))
            highest=seen
            assert int(c["rx_write_B"])==int(c["rx_read_B"])==int(s["replica_write_B"])
            assert int(s["lhb_write_B"])+int(s["replica_write_B"])==int(s["hbf_read_B"])==4096*int(s["hbf_submitted"])
            for k,key in enumerate(("lhb","replica")):
                prev[k]+=int(s[key+"_write_B"])-4096*int(c[key+"_evictions"])
                assert 0<=prev[k]<=highest[k]


def audit(root,archive,launches):
    gold=rows(archive/"t512/device.csv")
    ns=rows(launches)
    stages=[]
    paths=[]
    check=[]
    pairs=defaultdict(list)
    samples=[]
    for d in sorted(root.iterdir()):
        if not (d/"result.json").is_file():
            continue
        cfg=load(d/"config.json")
        result=load(d/"result.json")
        objs=load(d/"allocations.json")
        ref=load(archive/f't{cfg["tokens"]}/captured.json')
        memory_layout(d,cfg,result,objs)
        ran=bool(cfg["worker_sha256"])
        persistent={}
        slots=[]
        if ran:
            stats=rows(d/"summary.csv")
            times=rows(d/"timeline.csv")
            assert len(stats)==len(times)==result["operations"]
        clock=resident=offset=0
        assert len(result["steps"])==cfg["max_decode"]+1
        for j,rec in enumerate(result["steps"]):
            step=load(d/f"step{j}.json")
            assert j==rec["step"] and rec["first"]==offset
            assert all(step[k]==v for k,v in rec.items())
            coverage(cfg,step,objs,ref,persistent,slots)
            start=clock
            if (root/"release"/"plans"/d.name).exists():
                other=load(root/"release"/"plans"/d.name/f"step{j}.json")
                assert step["plan_sha256"]==other["plan_sha256"]
                assert step["launches"]==other["launches"] and step["batches"]==other["batches"]
            if not ran:
                offset+=step["operations"]
                continue
            service=0
            for m in step["launches"]:
                row={k:int(v) for k,v in stats[offset].items()}
                t=times[offset]
                assert t["kernel"]==m["kernel"]
                assert row["pass"]==int(t["pass"])==offset
                assert clock==int(t["start_fs"]) and int(t["initial_resident_B"])==resident
                assert clock+row["elapsed_fs"]==int(t["finish_fs"])<=int(t["drained_fs"])==clock+row["drained_fs"]
                assert all(row[k]==v for k,v in m["expected"].items())
                assert row["hbf_read_B"]==4096*row["hbf_submitted"]
                if cfg.get("store_policy")=="writeback":
                    before=int(stats[offset-1]["l2_dirty_B"]) if offset else 0
                    assert row["hbm_write_B"]==row["l2_writeback_B"]
                    assert before+row["l2_new_dirty_B"]==row["l2_dirty_B"]+row["l2_writeback_B"]
                else:
                    assert row["hbm_write_B"]==row["write_B"]
                assert row["entry_ns"]==(cfg["service"]["entry_ns"] if m["kind"]=="KERNEL" else 0)
                if m["kind"]=="KERNEL":
                    service+=row["elapsed_fs"]
                clock=int(t["drained_fs"])
                resident=row["l2_resident_B"]
                routes={objs[v[0]]["placement"] for v in m["views"].values()}
                if "direct" not in routes:
                    assert row["lhb_read_B"]==0
                if "staged" not in routes:
                    assert row["replica_read_B"]==row["replica_write_B"]==0
                if routes=={"local"}:
                    assert row["hbf_read_B"]==0
                if routes!={"local"}:
                    paths.append(dict(case=d.name,step=j,kernel=m["kernel"],
                        **{k:row[k] for k in ("hbf_read_B","replica_write_B","replica_read_B","lhb_read_B")}))
                offset+=1
            assert service/1e9==rec["kernel_us"] and clock==rec["end_fs"] and start==rec["start_fs"]
            assert (clock-start)/1e9==rec["device_us"]
            part=stats[step["first"]:offset]
            assert all(sum(int(x[k]) for x in part)==rec[k] for k in
                       ("events","read_B","write_B","hbm_read_B","hbm_write_B","hbf_read_B",
                        "hbf_submitted","lhb_read_B","replica_read_B","replica_write_B"))
            stages.append(dict(case=d.name,phase=rec["phase"],step=j,context=rec["context"],
                          operations=rec["operations"],kernels=rec["kernels"],device_us=rec["device_us"],
                          kernel_us=rec["kernel_us"],finish_fs=int(t["finish_fs"]),drained_fs=clock,
                          **{k:rec[k] for k in ("events","read_B","write_B","hbm_read_B","hbm_write_B",
                                               "hbf_read_B","hbf_submitted","lhb_read_B","replica_read_B",
                                               "replica_write_B","wall_s","worker_wait_s")}))
            if d.name.startswith("two-"):
                pairs[j].append((d.name,rec))
            if d.name=="full36":
                truth=[x for x in gold if x["phase"]==rec["phase"] and int(x["step"])==j]
                assert len(truth)==3 and all(int(z["device_nodes"])==rec["operations"] for z in truth)
                real=median(float(x["device_service_ms"])*1000 for x in truth)
                samples_ms=[]
                for rep in (1,2,3):
                    events=[x for x in ns if (x["tokens"],x["phase"],int(x["step"]),int(x["repeat"]))==
                            ("512",rec["phase"],max(j,1),rep)]
                    kernels=[x for x in step["launches"] if x["kind"]=="KERNEL"]
                    assert len(events)==len(kernels)
                    assert all((e["kernel"],e["role"])==(m["captured_symbol"],m["role"])
                               for e,m in zip(events,kernels))
                    samples_ms.append(sum(int(x["ns"]) for x in events)/1000)
                kernels_us=median(samples_ms)
                samples.append(dict(phase=rec["phase"],step=j,activities=rec["operations"],
                        a100_us=real,device_us=rec["device_us"],signed_pct=100*(rec["device_us"]/real-1),
                        kernels=rec["kernels"],a100_kernel_us=kernels_us,sim_kernel_us=rec["kernel_us"],
                        kernel_signed_pct=100*(rec["kernel_us"]/kernels_us-1)))
        assert offset==result["operations"]
        assert (clock if ran else None)==result["final_fs"]
        check.append(dict(case=d.name,layers=cfg["layers"],tokens=cfg["tokens"],prefix=cfg["prefix"],
                      executed=ran,operations=offset,steps=len(result["steps"]),objects=len(objs),
                      arena_B=result["arena_B"],wall_s=result["wall_s"],worker_s=result["worker_wait_s"]))
    for j,part in pairs.items():
        assert len({(x["events"],x["read_B"],x["write_B"]) for _,x in part})==1
        assert len({x["plan_sha256"] for k,x in part if k not in ("two-mixed","two-gapped")})==1
        for key,x in part:
            if key=="two-local":
                assert x["hbf_read_B"]==0
            elif not j:
                assert x["hbf_read_B"]==84410368
            elif key=="two-pressure":
                assert x["hbf_read_B"]>0
            else:
                assert x["hbf_read_B"]==0
    assert check
    if len(check)==10 and stages:
        assert len(pairs)==5 and all(len(v)==7 for v in pairs.values())
        assert len(samples)==2 and len(stages)==37
        assert all((root/"release"/"plans"/x["case"]/"result.json").exists() for x in check)
    for path,data in (("audit",check),("stages",stages),("paths",paths),("a100",samples)):
        if data:
            save(root/f"{path}.csv",data)
    print("checked",len(check),"cases,",len(stages),"executed forwards,",len(samples),"full A100 matches")


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
