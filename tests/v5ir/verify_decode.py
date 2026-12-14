"""Independent address, dependency, placement and archive checks for decode and compact GEMM."""
from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
import sys
import time
from statistics import median

import numpy as np

from launch_coverage import windows
from v5ir.checker import Buffer,replay
from v5ir.compact import TileGraph,spans
from v5ir.decode_gemm import build,bind
from v5ir.ir import require,Unsupported


def table(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def fails(func):
    try:
        func()
    except Unsupported:
        return
    raise AssertionError("unsupported input was accepted")


def buffers(plan,route="local",version=0):
    m,n,k=plan["shape"]
    return {key:Buffer((j+version+1)<<32,size,placement=route if key=="B" else "local",
                       allocation=key,version=version)
            for j,(key,size) in enumerate(zip("ABC",[m*k,n*k,m*n]))}


def simulate(ev,delay=None):
    # Unit service and controlled two-piece arrivals. Not a GPU timing model.
    def response(e,t):
        middle=e.nbytes//2
        return [(0,middle,t+8),(middle,e.nbytes-middle,t+8+300*int(e.id==delay))]
    return replay(ev,response,lambda e:max(1,e.work//16384))


def address_check(ev,binding,index,n,k,adds):
    """Check logical vectors against TN indexing, retaining multiplicity."""
    for code,begin,count in (("A",0,k),("B",index*64*k,64*k),("C",index*64,64)):
        offsets=np.concatenate([e.offsets for e in ev if e.tensor==code])
        require(len(offsets)==count and np.array_equal(np.sort(offsets),np.arange(begin,begin+count)),
                "missing, duplicate or misplaced logical elements")
        require(all(e.buffer==binding[code] for e in ev if e.tensor==code),"stale binding")
    require(sum(e.work for e in ev if e.kind=="MATMUL")==2*64*64*k and
            sum(e.work for e in ev if e.fn=="add")==adds,"incorrect executed work")
    require(sum(e.nbytes for e in ev if e.kind=="STORE")==128,"output mask")


def compare(ref,fast,verify_spans=True):
    require(len(ref)==len(fast),"different number of events")
    for a,b in zip(ref,fast):
        require((a.id,a.kind,a.deps,a.iteration,a.line,a.work,a.tensor,a.width,a.buffer,a.fn)==
                (b.id,b.kind,b.deps,b.iteration,b.line,b.work,b.tensor,b.width,b.buffer,b.fn),
                "different graph")
        if not a.tensor:
            continue
        require(a.nbytes==b.nbytes and np.array_equal(a.addresses,b.addresses),"different lanes")
        if verify_spans:
            runs=list(spans(b))
            width=runs[0][1]//a.width
            mat=a.addresses.reshape(len(runs),width)
            require(all(r[1]==width*a.width for r in runs)
                    and np.array_equal(mat[:,0],[r[0] for r in runs])
                    and np.array_equal(mat,mat[:,0,None]+np.arange(width)*a.width),
                    "broken strided ranges")
    first=next(e.id for e in ref if e.tensor=="B")
    for delay in [None,first]:
        require(simulate(ref,delay)==simulate(fast,delay),"different issue or completion")
    return len(ref)


def run_decode(root):
    plans={}
    checks=[]
    delay_rows=[]
    for name in ("out","qkv","logits","original","down"):
        prefix=root/name
        meta=read(prefix.with_suffix(".json"))
        require(meta["binding"]["same"],"inconsistent sampled output")
        p,audit=build(prefix)
        path=root/f"{name}.plan.json"
        path.write_text(json.dumps(p,indent=2)+"\n")
        p=read(path)
        launch=meta["launch"]
        m,n,k=p["shape"]
        actual={t:Buffer(addr,count) for t,addr,count in zip("ABC",meta["binding"]["addresses"],[k,n*k,n])}
        if name=="down":
            require(p==plans["original"],"independent Down mismatch")
        if name=="qkv":
            require(p==read(root/"import-qkv/decode.plan.json"),"CLI differs")
        plans[name]=p
        g=TileGraph(p,launch,actual)
        bound=g.rebind(launch,actual)
        gx,gy=g.gx,g.gy
        require(audit["B_bytes"]==2*n*k and audit["A_bytes"]==gx*gy*2*k and
                audit["C_bytes"]==2*n,"launch total")
        for x,y in [(0,0),(gx//2,gy//2),(gx-1,gy-1)]:
            ref=g.reference(bound,(x,y))
            address_check(ref,actual,x+y*gx,n,k,p["schedule"]["adds"])
            compare(ref,g.events(bound,(x,y)))
        start=g.events(bound,(0,0))
        delay=next(e.id for e in start if e.tensor=="B")
        for mode in ["local","direct","staged"]:
            b=g.rebind(launch,buffers(p,mode,2))
            now=g.events(b,(0,0))
            for delayed in (False,True):
                late=delay if delayed else None
                times=simulate(now,late)
                require(times==simulate(start,late),"artificial placement penalty")
                def first(pred):
                    return min(times[e.id][0] for e in now if pred(e))
                require(first(lambda e:e.tensor=="B" and e.iteration[0]==1)==0,"lost prefetch")
                compute=first(lambda e:e.kind=="MATMUL")
                require(compute==8+300*int(delayed),"data not ready")
                delay_rows.append(dict(case=name,placement=mode,delay=300*int(delayed),
                                       first_compute=compute,store=first(lambda e:e.kind=="STORE"),
                                       finish=max(t[1] for t in times.values())))
        fails(lambda:bind(p,dict(launch,kernel="Kernel2"),p["shape"],actual))
        fails(lambda:bind(p,launch,[1,n,k+64],actual))
        fails(lambda:bind(p,launch,p["shape"],dict(actual,C=replace(actual["C"],placement="direct"))))
        fails(lambda:bind(p,launch,p["shape"],dict(actual,B=replace(actual["B"],count=k))))
        fails(lambda:g.events(bound,(gx,0)))
        checks.append(dict(case=name,**audit,N=n,K=k,slots=p["schedule"]["slots"],
                           slices=p["schedule"]["slices"],adds=p["schedule"]["adds"],
                           events=len(start),plan_bytes=path.stat().st_size,digest=p["digest"]))
        print(name,len(start),audit,flush=True)
    table(root/"checks.csv",checks)
    table(root/"response.csv",delay_rows)
    return plans


def benchmark(root,plans,split,old):
    groups=[("decode",n,plans[n]) for n in ("down","out","qkv","logits")]
    for family,folder,names in [
        ("split",split,("out","down","down1k","down2k","gate")),
        ("unsplit",old,("gate512","qkv512","qkv1024","out1024","qkv2048",
                        "gate1024","out2048","gate2048"))]:
        groups.extend((family,n,read(folder/f"{n}.plan.json")) for n in names)
    checks,raw,stats,sweeps=[],[],[],[]
    for family,name,p in groups:
        launch=dict(kernel=p["kernel"]["name"],**p["kernel"]["resources"])
        bf=buffers(p)
        t=time.perf_counter_ns()
        g=TileGraph(p,launch,bf)
        prep=(time.perf_counter_ns()-t)/1e6
        bound=g.rebind(launch,bf)
        coords=((0,0),(min(2,g.gx-1),min(1,g.gy-1)),(g.gx-1,g.gy-1))
        for xy in coords:
            ref=g.reference(bound,xy)
            ev=g.events(bound,xy)
            ne=compare(ref,ev)
            checks.append(dict(family=family,name=name,x=xy[0],y=xy[1],events=ne,
                               bytes=sum(e.nbytes for e in ref),patterns=g.unique_patterns))
        alt=g.rebind(launch,buffers(p,"staged",1))
        compare(g.reference(alt,coords[-1]),g.events(alt,coords[-1]),False)
        # Warm samples. Use identical replay engine, same callback, no access to
        # individual addresses during timing. Address equivalence tested above.
        if family=="decode" or (family,name) in (("split","gate"),("split","down1k"),
                                                ("unsplit","gate512"),("unsplit","qkv512")):
            xy=coords[-1]
            values={"reference":[],"compact":[]}
            for i in range(7):
                for label,func in ([("reference",g.reference),("compact",g.events)][::1 if i%2 else -1]):
                    t=time.perf_counter_ns()
                    events=func(bound,xy)
                    middle=time.perf_counter_ns()
                    times=simulate(events)
                    finish=time.perf_counter_ns()
                    values[label].append((finish-t)/1e6)
                    raw.append(dict(family=family,name=name,iteration=i,mode=label,
                                    make_ms=(middle-t)/1e6,replay_ms=(finish-middle)/1e6,
                                    total_ms=(finish-t)/1e6,ready=max(u[1] for u in times.values())))
                    del events,times
            ref_ms,compact_ms=map(median,values.values())
            stats.append(dict(family=family,name=name,events=ne,prepare_ms=prep,
                              reference_ms=ref_ms,compact_ms=compact_ms,speedup=ref_ms/compact_ms))
            print("bench",family,name,round(prep,2),round(ref_ms,2),round(compact_ms,2),flush=True)
        if family=="decode":
            # Every physical CTA, each independently. No simulated inter-CTA contention.
            total=Counter()
            t=time.perf_counter_ns()
            for y in range(g.gy):
                for x in range(g.gx):
                    now=g.events(bound,(x,y))
                    times=simulate(now)
                    require(times[0][0]==0 and len(times)==len(now),"incomplete")
                    for e in now:
                        if e.tensor:
                            total[e.tensor]+=e.nbytes
            elapsed=(time.perf_counter_ns()-t)/1e6
            m,n,k=p["shape"]
            require(total==dict(A=g.gx*g.gy*k*2,B=n*k*2,C=n*2),"full grid totals")
            sweeps.append(dict(name=name,ctas=g.gx*g.gy,events=g.gx*g.gy*ne,
                               **total,wall_ms=elapsed,prepare_ms=prep))
    table(root/"equivalence.csv",checks)
    table(root/"samples.csv",raw)
    table(root/"benchmark.csv",stats)
    table(root/"grid.csv",sweeps)


def match(root,plans,split,a100):
    entries=iter(csv.DictReader((split/"matches.csv").read_text().splitlines()))
    keys={"oproj":"out","qkv":"qkv","down":"down","logits":"logits"}
    rows=[]
    for n in (512,1024,2048):
        for row,node in windows(a100/f"t{n}",n):
            old=next(entries)
            require(all(old[k]==str(v) for k,v in row.items()),"older audit mismatch")
            kind,digest=old["match"],old["digest"]
            if row["phase"]=="decode" and row["role"] in keys:
                key=keys[row["role"]]
                plan=plans[key]
                # Kernel2 is only the short name. Verify the full C++ specialization.
                require(kind=="other" and node["symbol"]==plan["kernel"]["name"] and
                        all(node[k]==v for k,v in plan["kernel"]["resources"].items()),
                        "wrong actual launch")
                kind="decode_"+key
                digest=plan["digest"]
            rows.append(dict(**row,match=kind,digest=digest))
    require(next(entries,None) is None,"unmatched rows")
    table(root/"matches.csv",rows)
    stats=[]
    for phase in ("prefill","decode","all"):
        group=[r for r in rows if r["phase"]==phase or phase=="all"]
        total=sum(r["ns"] for r in group)
        for key in sorted({r["match"] for r in group}):
            picked=[r for r in group if r["match"]==key]
            ns=sum(r["ns"] for r in picked)
            stats.append(dict(phase=phase,match=key,count=len(picked),total=len(group),ns=ns,
                              pct=round(100*ns/total,6)))
    table(root/"coverage.csv",stats)
    print("other",[r for r in stats if r["match"]=="other"],flush=True)


if __name__=="__main__":
    root,split,old,a100=[Path(arg).resolve() for arg in sys.argv[1:]]
    plans=run_decode(root)
    match(root,plans,split,a100)
    benchmark(root,plans,split,old)
    print("all checks passed")
