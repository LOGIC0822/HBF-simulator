"""Check the Split-K handoff with fixed traces, rebinding, and synthetic delays."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from launch_coverage import windows
from v5ir import split_gemm as split
from v5ir.checker import Buffer, replay
from v5ir.import_gemm import header
from v5ir.ir import require, Unsupported


def table(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def rejects(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError("unverified case accepted")


def allocations(plan,data,route="local"):
    m,n,k=plan["shape"]
    return {t:Buffer(base,size,placement=route if t=="B" else "local",
                     version=7 if t=="C" else 0,allocation=t)
            for t,base,size in zip("ABC",data,[m*k,n*k,m*n])}


def check_tile(plan,bound,xy,anchors):
    """Check event vectors against the CTA addresses and z boundaries from the trace."""
    ev=split.events(plan,bound,xy)
    m,n,k=plan["shape"]
    bm,bn,bk,_,nw=plan["tile"]
    cuts=plan["partitions"]
    for z,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        a,b,c=anchors[(*xy,z)]
        work=extra=0
        segments=set()
        read,store=[],[]
        for e in ev:
            if e.iteration[0]!=z:
                continue
            require(all(j<e.id for j in e.deps),"bad edge")
            if e.kind=="MATMUL":
                work+=e.work
            elif e.kind=="ELEMENTWISE":
                extra+=e.work
            elif e.tensor=="C":
                write=e.kind=="STORE"
                (store if write else read).extend(e.addresses)
                require(e.buffer.version==bound.bind["C"].version+z+int(write),"incorrect C version")
            else:
                _,step,band=e.iteration
                key=(e.tensor,step,band)
                require(key not in segments and e.kind=="LOAD","bad operand")
                segments.add(key)
                is_a=e.tensor=="A"
                base=a if is_a else b
                height=min(m,bm) if is_a else bn
                rows=np.arange(32*band,min(height,32*band+32))
                expected=base+2*(rows[:,None]*k+step*bk+np.arange(bk))
                require(np.array_equal(e.addresses,expected.ravel()),"wrong A/B lane")
        expected=c+2*(np.arange(min(m,bm))[:,None]*n+np.arange(bn))
        require(np.array_equal(np.sort(store),expected.ravel()) and
                (np.array_equal(np.sort(read),expected.ravel()) if z else not read),"wrong C")
        require(work==2*bm*bn*(hi-lo) and extra==int(z>0)*min(bm,m)*bn,"incorrect work")
        require(len(segments)==((min(m,bm)+31)//32+bn//32)*((hi-lo)//bk),"missing issue")
    return ev


def experiment(name,plan,ev,other):
    # Merge independent output tiles into one invocation of the original checker.
    both=ev+[replace(e,id=e.id+len(ev),deps={i+len(ev) for i in e.deps}) for e in other]
    nw=plan["tile"][-1]
    parts=len(plan["partitions"])-1
    late_store=max(e.id for e in ev if e.kind=="STORE" and e.iteration[0]==0)
    rows=[]
    cases=("base","late_store","late_B0","late_B1","late_C")
    for test in cases:
        def returns(e,t):
            z=e.iteration[0]
            late=(e.id<len(ev) and
                  ((e.tensor=="B" and e.iteration[1:]==(0,0) and test==f"late_B{z}") or
                   (e.tensor=="C" and test=="late_C" and e.iteration==(1,0))))
            n=e.nbytes//2
            return [(0,n,t+8),(n,n,t+8+300*int(late))]
        def service(e):
            if e.kind=="MATMUL":
                return e.work//(nw*4096)
            return 1+300*int(test=="late_store" and e.id==late_store)
        t=replay(both,returns,service)
        end=0
        for z in range(parts):
            local=[e for e in ev if e.iteration[0]==z]
            first=min(t[e.id][0] for e in local if e.tensor=="B")
            compute=max(t[e.id][1] for e in local if e.kind=="MATMUL")
            c=[t[e.id] for e in local if e.kind=="LOAD" and e.tensor=="C"]
            require(first==0 and ((not c) if z==0 else min(c)[0]==max(compute,end)),
                    "missing or unnecessary partition wait")
            if z==1:
                c1=min(c)[0]
                dot1=compute
            end=max(t[e.id][1] for e in local if e.kind=="STORE")
            if z==0:
                visible=end
        sibling=max(t[i][1] for i in range(len(ev),len(both)))
        rows.append(dict(name=name,case=test,first_B1=0,compute1=dot1,visible0=visible,
                         first_read_C1=c1,finish=end,neighbor=sibling))
    base,store,b0,b1,c1=rows
    require(len({r["neighbor"] for r in rows})==1 and store["visible0"]==base["visible0"]+300
            and store["compute1"]==b0["compute1"]==base["compute1"]
            and b1["visible0"]==base["visible0"] and b1["compute1"]==base["compute1"]+300
            and c1["first_read_C1"]==base["first_read_C1"]
            and all(r["finish"]>base["finish"] for r in rows[1:]),"wrong delay propagation")
    return rows


def corrupt(prefix,launch,data):
    read=split._read
    for suffix,field,cond in [
            ("warps","flag",lambda r:r["z"]=="1"),("warps","A",lambda r:r["z"]=="1"),
            ("ops","event",lambda r:r["event"]=="P"),("ops","event",lambda r:r["event"]=="F"),
            ("ops","event",lambda r:r["event"]=="Q"),("ops","base",lambda r:r["event"]=="R"),
            ("ops","base",lambda r:r["event"]=="S"),("ops","arg",lambda r:r["event"]=="W")]:
        def tampered(p,s):
            done=False
            for r in read(p,s):
                if not done and s==suffix and cond(r):
                    done=True
                    if field=="event":
                        continue
                    r[field]=str(int(r[field])+1)
                yield r
        with patch.object(split,"_read",tampered):
            rejects(lambda:split.build(prefix,launch,data))


def verify(root,old,a100):
    cases=[("out",root/"samples",4,"out512","oproj"),
           ("down",old/"holdout",16,"down512","down"),
           ("down1k",root/"samples",10,"down1024","down"),
           ("down2k",root/"samples",16,"down2048","down"),
           ("gate",old/"validation",22,"gate1","gate_up"),
           ("repeat",root/"samples",22,"gate1","gate_up")]
    plans={}
    checks,delays,binds=[],[],[]
    for name,base,num,case,role in cases:
        trace,=(base/"traces").glob(f"kernel-{num}-*.trace.xz")
        launch=header(trace)
        data=json.loads((base/f"{case}.json").read_text())
        require(data["same"],"different sampled result")
        plan,audit=split.build(root/name,launch,data)
        key=(data["shape"][0],role)
        if name=="repeat":
            require(plan==plans[key],"plan changed with addresses or polling counts")
            require(audit["poll_instructions"]!=checks[-1]["polls"],"identical poll control")
        else:
            plans[key]=plan
        if name=="out":
            require(json.loads((root/"import-out/split.plan.json").read_text())==plan,"CLI mismatch")
            corrupt(root/name,launch,data)
        path=root/f"{name}.plan.json"
        path.write_text(json.dumps(plan,indent=2)+"\n")
        plan=json.loads(path.read_text())
        shape=plan["shape"]
        alloc=allocations(plan,data["addresses"])
        b=split.bind(plan,launch,shape,alloc)
        gx,gy,gz=launch["grid"]
        anchors={(int(r["x"]),int(r["y"]),int(r["z"])):tuple(int(r[t]) for t in "ABC")
                 for r in split._read(root/name,"warps") if r["w"]=="0"}
        a=check_tile(plan,b,(0,0),anchors)
        other=check_tile(plan,b,(gx-1,gy-1),anchors)
        check_tile(plan,b,(2,gy//2),anchors)
        timing=experiment(name,plan,a,other)
        delays.extend(timing)
        for route in ("direct","staged"):
            moved=allocations(plan,[1<<32,2<<32,3<<32],route)
            alt=split.events(plan,split.bind(plan,launch,shape,moved),(0,0))
            require(len(a)==len(alt),"event count")
            for e,f in zip(a,alt):
                require((e.id,e.deps,e.iteration,e.tensor,e.kind,e.work)==
                        (f.id,f.deps,f.iteration,f.tensor,f.kind,f.work),"route-dependent dependencies")
                if f.tensor:
                    require(np.array_equal(e.offsets,f.offsets) and f.buffer.base==moved[f.tensor].base
                            and f.buffer.placement==moved[f.tensor].placement,"route address")
            require(experiment(name,plan,alt,other)==timing,"latency changed on placement alone")
            binds.append(dict(name=name,route=route,events=len(alt),equal_response=True))
        rejects(lambda:split.bind(plan,launch,shape,dict(alloc,C=replace(alloc["C"],placement="direct"))))
        rejects(lambda:split.bind(plan,dict(launch,grid=[gx,gy,gz+1]),shape,alloc))
        rejects(lambda:split.bind(plan,launch,[shape[0],shape[1],1],alloc))
        rejects(lambda:split.bind(dict(plan,order="bad"),launch,shape,alloc))
        m,n,k=shape
        raw=audit["raw_bytes"]
        require(raw["T"]==gy*n*k*2 and raw["S"]==gz*m*n*2 and
                (m==1 or audit["extra_A"]==audit["extra_C"]==0),"unexpected operand traffic")
        row=dict(name=name,ctas=audit["ctas"],warps=audit["warps"],order=plan["order"],
                 bounds="/".join(map(str,plan["partitions"])),slots=plan["tile"][3],
                 flags=audit["flag_addresses"],polls=audit["poll_instructions"],
                 A=2*gx*m*k,B=2*gy*n*k,C_read=2*(gz-1)*m*n,C_write=2*gz*m*n,
                 unbound_A=audit["extra_A"],unbound_C=audit["extra_C"],events=len(a),
                 plan_bytes=path.stat().st_size,digest=plan["digest"])
        checks.append(row)
        print(name,row["bounds"],row["order"],row["events"],timing[0],flush=True)
    table(root/"checks.csv",checks)
    table(root/"delays.csv",delays)
    table(root/"rebind.csv",binds)
    # Exact alignment with the earlier audit. No past results are modified.
    historical=iter(csv.DictReader((old/"launch_match.csv").read_text().splitlines()))
    updated=[]
    for length in (512,1024,2048):
        for row,node in windows(a100/f"t{length}",length):
            prior=next(historical)
            require(all(prior[k]==str(v) for k,v in row.items()),"different workload")
            kind={"trace":"unsplit","automatic":"compiler","uncovered":"other"}[prior["classification"]]
            digest=prior["ir_sha256"]
            if prior["reason"].startswith("Split-K"):
                key=(length if row["phase"]=="prefill" else 1,row["role"])
                p=plans[key]
                doc=p["kernel"]
                require(doc["name"]==node["kernel"] and
                        all(node[k]==v for k,v in doc["resources"].items()),"different specialization")
                kind="split_tail" if key[0]==1 else "split_full"
                digest=p["digest"]
            updated.append(dict(**row,match=kind,digest=digest))
    require(next(historical,None) is None,"missing record")
    table(root/"matches.csv",updated)
    stats=[]
    for scope in ("prefill","decode","all"):
        part=[r for r in updated if scope=="all" or r["phase"]==scope]
        total=sum(r["ns"] for r in part)
        for match in ("compiler","unsplit","split_full","split_tail","other"):
            selected=[r for r in part if r["match"]==match]
            ns=sum(r["ns"] for r in selected)
            stats.append(dict(phase=scope,match=match,count=len(selected),total=len(part),ns=ns,
                              pct=round(ns*100/total,6)))
    table(root/"coverage.csv",stats)
    print("all checks passed")


if __name__=="__main__":
    verify(*(Path(p).resolve() for p in sys.argv[1:]))
