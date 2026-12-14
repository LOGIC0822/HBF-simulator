"""Check recorded v5 session dependencies and compare to archived launch windows."""
import csv, json, hashlib, statistics as st, sys
from pathlib import Path


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,data):
    with path.open("w") as f:
        out = csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def inspect(d):
    """Read the actual worker protocol separately. Each recorded predecessor
    must have finished before its dependent becomes eligible on that launch.
    """
    m = json.loads((d/"run.json").read_text())
    plan = (d/"plan.txt").read_bytes()
    assert hashlib.sha256(plan).hexdigest()==m["input_sha256"]
    lines=iter(plan.decode().splitlines())
    head=next(lines).split()
    assert head[0] in ("v5-worker-3","v5-worker-4","v5-worker-5","v5-worker-6")
    limit=int(head[-1])
    for _ in range(10):
        next(lines)
    logs={}
    for row in rows(d/"events.csv"):
        key=tuple(int(row[k]) for k in ("pass","tile","event"))
        assert key not in logs
        logs[key]=row
    edges=checked=0
    stats=rows(d/"summary.csv")
    times=rows(d/"timeline.csv")
    assert len(stats)==len(times)==len(m["launches"])==int(head[2])
    prev_at=warm=0
    for k,(t,s,item) in enumerate(zip(times,stats,m["launches"])):
        assert t["kernel"]==item["kernel"] and prev_at==int(t["start_fs"])
        assert warm==int(t["initial_resident_B"])
        assert prev_at+int(s["elapsed_fs"])==int(t["finish_fs"])<=int(t["drained_fs"])==prev_at+int(s["drained_fs"])
        prev_at,warm=int(t["drained_fs"]),int(s["l2_resident_B"])
        assert all(int(s[x])==v for x,v in item["expected"].items())
        assert int(s["hbf_read_B"])==4096*int(s["hbf_submitted"])
        assert int(s["read_B"])==sum(int(s.get(x,0)) for x in ("hit_B","merged_B","miss_B","sm_joined_B"))
        if m.get("store_policy")=="writeback":
            before=int(stats[k-1]["l2_dirty_B"]) if k else 0
            assert int(s["hbm_write_B"])==int(s["l2_writeback_B"])
            assert before+int(s["l2_new_dirty_B"])==int(s["l2_dirty_B"])+int(s["l2_writeback_B"])
        else:
            assert int(s["hbm_write_B"])==int(s["write_B"])
        name,form,slots,num=next(lines).split()
        assert name==item["kernel"] and int(slots)==int(t["slots_per_sm"])
        for _ in range(int(num)):
            next(lines)
        tiles,depth,ops=map(int,next(lines).split())
        shift=[list(map(int,next(lines).split())) for _ in range(tiles)]
        assert int(s["events"])==ops*tiles and int(s["ctas"])==depth*tiles
        for i in range(ops):
            z,kind,tensor,version,work,ndeps,nruns,*deps=next(lines).split()
            if head[0]!="v5-worker-3" and form=="variable" and not int(nruns):
                special,lanes,cross,warps,ld,st,panels,*deps=map(int,deps)
                assert 1<=cross<=warps and (not panels or (ld and kind=="MATMUL"))
            spans=[list(map(int,next(lines).split())) for _ in range(int(nruns))]
            volume=sum(w*n for _,w,n,_ in spans)
            assert len(deps)==int(ndeps)
            for tile in range(min(tiles,limit)):
                if form=="variable" and int(z)>=limit:
                    continue
                rec=logs[k,tile,i]
                assert (z,kind,tensor,version,work)==tuple(rec[x] for x in ("z","kind","tensor","version","work"))
                assert int(rec["bytes"])==volume
                if spans:
                    j="ABC".index(tensor) if form=="regular" else 0
                    assert int(rec["first_address"])==spans[0][0]+shift[tile][j]
                assert 0<=int(rec["ready_fs"])<=int(rec["enqueue_or_service_fs"])<=int(rec["done_fs"])<=int(s["elapsed_fs"])
                for dep in deps:
                    assert int(logs[k,tile,int(dep)]["done_fs"])<=int(rec["ready_fs"])
                checked+=1
                edges+=len(deps)
    assert next(lines,None) is None and checked==len(logs)
    return dict(case=d.name,kernels=len(times),events=sum(int(s["events"]) for s in stats),
                logged=checked,edges=edges,device_us=prev_at/1e9,worker_s=m["worker_seconds"])


def verify(root,front):
    controls={r["case"]:r for r in rows(front/"semantics.csv")}
    history=rows(front/"launches.csv")
    audit=[]
    for d in sorted(root.iterdir()):
        if (d/"timeline.csv").is_file():
            audit.append(inspect(d))
    save(root/"audit.csv",audit)
    semantic=[]
    for n in (512,1024,2048):
        for key,refs in [(f"prefill{n}local",[f"prefill{n}"]),
                         (f"decode{n}local",[f"decode{n}_1_1",f"decode{n}_1_2"])]:
            case=rows(root/key/"summary.csv")
            assert len(case)==len(refs)
            for r,tag in zip(case,refs):
                ref=controls[tag]
                for field,old in zip(("ctas","events","flops","read_B","write_B"),
                                     ("ctas","events","dot_ops","read_bytes","write_bytes")):
                    assert r[field]==ref[old],(tag,field,r[field],ref[old])
                semantic.append(dict(case=tag,**{k:r[k] for k in ("ctas","events","flops","read_B","write_B","hit_B","hbm_read_B")}))
            if len(case)==2:
                assert int(case[1]["read_B"])==int(case[0]["write_B"])+384
                assert case[1]["hbm_read_B"]=="0" and case[1]["read_B"]==case[1]["hit_B"]
    norm=rows(root/"norm512local/summary.csv")[0]
    for field,old in zip(("ctas","events","flops","read_B","write_B"),("ctas","events","dot_ops","read_bytes","write_bytes")):
        assert norm[field]==controls["norm2"][old]
    save(root/"semantic.csv",semantic)

    for case,pages in [("layer512-",8192),("gates-",49152),("decode512",514)]:
        old=None
        for tag in ("local","direct","staged"):
            d=root/(case+tag)
            body=(d/"plan.txt").read_bytes().split(b"\n",2)[2]
            if old is not None:
                assert body==old
            old=body
            results=rows(d/"summary.csv")
            page_count=[int(x["hbf_submitted"]) for x in results]
            assert sum(page_count)==(0 if tag=="local" else pages)
            assert tag=="local" or page_count[8 if case=="layer512-" else 0]==pages
            assert sum(int(x["replica_write_B"]) for x in results)==(4096*pages if tag=="staged" else 0)
    comp=[]
    summary=[]
    for n,tag in [(512,"local"),(512,"direct"),(512,"staged"),(1024,"local"),(2048,"local")]:
        d=root/f"layer{n}-{tag}"
        data=rows(d/"summary.csv")
        times=rows(d/"timeline.csv")
        assert len(data)==len(times)==25
        for phase,prefix in (("prefill","prefill."),("decode","decode1.")):
            ref=[x for x in history if x["step"]=="1" and x["phase"]==phase and int(x["tokens"])==n]
            totals=[0.,0.,0.]
            pred=0
            subset=[]
            for t,v in zip(times,data):
                if not t["kernel"].startswith(prefix):
                    continue
                subset.append(v)
                name=t["kernel"][len(prefix):]
                role={"attention":"prefill_attention","attention.split":"decode_attention_tiles",
                      "attention.reduce":"decode_attention_reduce"}.get(name,name)
                idx=min(int(x["index"]) for x in ref if x["role"]==role)
                pts=sorted((int(x["repeat"]),int(x["ns"])/1000) for x in ref
                           if x["role"]==role and int(x["index"])==idx)
                assert [i for i,_ in pts]==[1,2,3]
                a100=st.median(u for _,u in pts)
                us=int(v["elapsed_fs"])/1e9
                pred+=us
                for i,u in pts:
                    totals[i-1]+=u
                if tag=="local":
                    comp.append(dict(tokens=n,phase=phase,role=role,index=idx,a100_us=a100,sim_us=us,
                                     signed_pct=100*(us/a100-1),**{x:v[x] for x in ("read_B","write_B","hbm_read_B","hbm_write_B")}))
            measured=st.median(totals)
            summary.append(dict(tokens=n,route=tag,phase=phase,launches=len(subset),sim_us=pred,
                                a100_us=measured if tag=="local" else "",
                                signed_pct=100*(pred/measured-1) if tag=="local" else "",
                                **{k:sum(int(x[k]) for x in subset) for k in ("read_B","write_B","hbm_read_B","hbm_write_B","replica_read_B","replica_write_B","hbf_read_B","hbf_submitted")}))
    save(root/"layer.csv",summary)
    save(root/"operators.csv",comp)
    print("checked",len(audit),"programs,",sum(t["logged"] for t in audit),"events,",sum(t["edges"] for t in audit),"dependencies")
    for r in summary:
        print(*list(r.values())[:7])

if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
