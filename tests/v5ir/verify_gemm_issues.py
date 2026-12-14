"""Validate trace-bound GEMM plans using local A100 archives and synthetic returns.

Run with PYTHONPATH=. python3 tests/v5ir/verify_gemm_issues.py RESULTS A100 AUDIT_CSV.
Only outputs under RESULTS are written. No GPU, SDK or clock calibration needed.
"""
import csv
import json
import lzma
import sys
from pathlib import Path

import numpy as np

from launch_coverage import windows, summarize
from v5ir.checker import Buffer, replay
from v5ir.ir import Unsupported, require
from v5ir.trace_gemm import build, bind, events, mapping


CASES = [
    ("gate512",512,"gate_up","discovery"),
    ("qkv512",512,"qkv","check"),
    ("qkv1024",1024,"qkv","check"),
    ("out1024",1024,"oproj","check"),
    ("qkv2048",2048,"qkv","holdout"),
    ("gate1024",1024,"gate_up","holdout"),
    ("out2048",2048,"oproj","additional"),
    ("gate2048",2048,"gate_up","additional"),
]


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def check_header(path, launch):
    with lzma.open(path,"rt") as f:
        info = dict(next(f).strip().split(" = ",1) for _ in range(7))
    def dim(key):
        return list(map(int,info[key].strip("()").split(",")))
    require(info["-kernel name"]==launch["kernel"] and int(info["-binary version"])==80
            and dim("-grid dim")==launch["grid"] and dim("-block dim")==launch["block"]
            and int(info["-shmem"])==launch["smem"] and int(info["-nregs"])==launch["registers"],
            "mismatched trace header")


def check_expansion(plan, bound, pid, row, col):
    m,n,k = plan["shape"]
    ev = events(plan, bound, pid)
    loads = set()
    for e in ev:
        require(all(i<e.id for i in e.deps), "future dependency")
        if e.kind=="LOAD":
            step, j = e.iteration
            a = j>=8
            require(e.tensor==("A" if a else "B") and e.nbytes==4096, "incorrect stripe")
            begin = (128*row+(j-8)*32) if a else (256*col+j*32)
            expected = np.arange(begin,begin+32)[:,None]*k + 64*step + np.arange(64)
            require(e.iteration not in loads,"duplicate stripe")
            loads.add(e.iteration)
        elif e.kind=="STORE":
            require(e.tensor=="C" and e is ev[-1], "incorrect epilogue")
            expected = (row*128+np.arange(128))[:,None]*n + col*256 + np.arange(256)
        else:
            require(e.kind=="MATMUL" and e.work>0, "unknown compute")
            continue
        require(np.array_equal(e.addresses, bound.bind[e.tensor].base+2*expected.ravel()),"address mismatch")
    require(loads=={(s,i) for s in range(64) for i in range(12)} and
            sum(e.work for e in ev)==2*128*256*k and ev[-1].kind=="STORE","incomplete CTA")
    return ev


def response(ev, delayed):
    # Delays have arbitrary units and apply only to the last half of one stripe.
    def returns(e,t):
        tail = 300 if e.iteration==(delayed,0) else 0
        return [(0,2048,t+10),(2048,2048,t+10+tail)]
    times = replay(ev,returns,lambda e:max(1,e.work//32768))
    issued = {e.iteration:times[e.id][0] for e in ev if e.kind=="LOAD"}
    result = dict(delayed_B="none" if delayed is None else delayed,
                  first_compute=next(times[e.id][0] for e in ev if e.kind=="MATMUL"),
                  **{f"B{k}":issued[k,0] for k in range(5)}, A2=issued[2,8],
                  store_ready=times[ev[-1].id][0],finish=times[ev[-1].id][1])
    return result


def rejects(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError("accepted unverified input")


def validate(root, a100, audit):
    class Fixture:
        def __init__(self, rows):
            self.rows = rows
        def read_text(self):
            return "x,y,m_tile,n_tile\n"+"".join(
                f"{i%3},{i//3},{v//3},{v%3}\n" for i,v in enumerate(self.rows))
    for wrong in [[0,1,2,3,4,4],[0,2,1,3,4,5],[1,2,3,4,5]]:
        rejects(lambda: mapping(Fixture(wrong),3,2))
    plans = {}
    checks, timing, changes = [], [], []
    pattern = None
    for name,t,role,sample in CASES:
        meta = json.loads((root/f"{name}.summary.json").read_text())
        nodes = json.loads((a100/f"t{t}/captured.json").read_text())["prefill"][str(t)]["nodes"]
        source = root.parent/meta["source"]
        launch = next(x for x in nodes if x["role"]==role and x["layer"]==0)
        check_header(source, launch)
        plan = build(root/name, launch)
        m,n,k = plan["shape"]
        require([m,n,k]==[t,dict(qkv=6144,oproj=4096,gate_up=24576)[role],4096],"shape")
        if sample!="discovery":
            found = json.loads((source.parent.parent/(name+".json")).read_text())
            require(found["addresses"]==meta["addresses"] and found["dtype"]=="bf16" and
                    found["shape"]==[m,n,k] and found["strides"]==[[k,1],[k,1],[n,1]] and
                    found["same"],"bad binding")
        if pattern is None:
            pattern = plan["schedule"]
        require(plan["schedule"]==pattern,"different instruction schedule")
        out = root/f"{name}.plan.json"
        out.write_text(json.dumps(plan,indent=2)+"\n")
        plan = json.loads(out.read_text())
        plans[t,role] = plan
        bindings = {key:Buffer(base,count) for key,base,count in
                    zip("ABC",meta["addresses"],[m*k,n*k,m*n])}
        bound = bind(plan, launch, [m,n,k], bindings)
        gx,gy,_ = launch["grid"]
        coords = {(int(r["x"]),int(r["y"])):(int(r["m_tile"]),int(r["n_tile"]))
                  for r in csv.DictReader((root/f"{name}.map.csv").read_text().splitlines())}
        for x,y in [(0,0),(2,1),(gx-1,gy-1)]:
            ev = check_expansion(plan,bound,(x,y,0),*coords[x,y])
            if x==0:
                trio = [response(ev,d) for d in [None,0,2]]
                a,b,c = trio
                require(a["B1"]==b["B1"]==0 and a["B2"]==a["first_compute"]
                        and b["B2"]==a["B2"]+300 and b["finish"]==a["finish"]+300,
                        "incorrect initial overlap")
                require(c["B3"]==a["B3"] and c["B4"]>a["B4"] and c["finish"]>a["finish"],
                        "incorrect steady-state overlap")
                timing.extend(dict(name=name,**item) for item in trio)
                # Vary the base address and placement separately from the issue plan.
                for j,route in enumerate(("local","direct","staged"),1):
                    other = dict(bindings,B=Buffer(j<<32,n*k,placement=route))
                    rebound = bind(plan,launch,[m,n,k],other)
                    changed = check_expansion(plan,rebound,(x,y,0),*coords[x,y])
                    require(len(changed)==len(ev),"event count after rebind")
                    for old,cur in zip(ev,changed):
                        require((old.id,old.kind,old.iteration,old.tensor,old.work,old.deps)==
                                (cur.id,cur.kind,cur.iteration,cur.tensor,cur.work,cur.deps),
                                "graph changed on rebind")
                        if cur.tensor:
                            require(np.array_equal(old.offsets,cur.offsets) and
                                    cur.buffer==other[cur.tensor],"wrong buffer after rebind")
                    require([response(changed,d) for d in (None,0,2)]==trio,
                            "placement introduced artificial timing")
                    changes.append(dict(name=name,placement=route,new_B=j<<32,
                                        checked_events=len(changed),same_dependencies=True,
                                        same_response_if_same_returns=True))
        rejects(lambda:bind(plan,launch,[m,n,k+64],bindings))
        rejects(lambda:bind(plan,dict(launch,grid=[gx,gy,2]),[m,n,k],bindings))
        rejects(lambda:bind(dict(plan,shape=[m,n,k+64]),launch,[m,n,k+64],bindings))
        rejects(lambda:build(root/name,next(r for r in nodes if r["role"]=="down")))
        checks.append(dict(name=name,sample=sample,ctas=meta["ctas"],warps=meta["warps"],
                           order=plan["kernel"]["source"]["order"],**plan["cta_errors"],
                           differences=meta["order_mismatches"],expanded=3,events=len(ev),
                           hmma=meta["hmma_per_warp"],digest=plan["digest"]))
    table(root/"checks.csv",checks)
    table(root/"response.csv",timing)
    table(root/"rebind.csv",changes)
    positions = []
    for i in range(64):
        q = pattern["prologue"][i] if i < len(pattern["prologue"]) else pattern["steady"]
        base = i*pattern["hmma"]
        positions.append(dict(k=i,issue=[base+r["at"] for r in q["reads"]],
                              preceding_gates=[i+r["after"] for r in q["reads"]],
                              wait=base+q["wait"],last_shared_read=base+q["last"]))
    table(root/"positions.csv",positions)
    # Validate classification with each individual archived launch. The A100
    # archives do not establish the addresses or hidden library parameters.
    records = list(csv.DictReader(audit.read_text().splitlines()))
    entries = iter(records)
    rows = []
    for t in [512,1024,2048]:
        for row,node in windows(a100/f"t{t}",t):
            r = next(entries)
            require(all(str(v)==r[k] for k,v in row.items()),"different archive window")
            p = plans.get((t,node["role"])) if row["phase"]=="prefill" else None
            if p is not None:
                d = p["kernel"]
                require(r["classification"]=="uncovered" and d["name"]==node["kernel"]
                        and all(node[k]==v for k,v in d["resources"].items()),"key conflict")
                r = dict(r,classification="trace",reason="metadata match only",ir_sha256=p["digest"])
            rows.append(dict(r,ns=row["ns"]))
    require(next(entries,None) is None,"missing windows")
    table(root/"launch_match.csv",rows)
    stats = summarize(rows)
    table(root/"coverage.csv",stats)
    total = sum(r["ns"] for r in rows)
    reasons = {}
    for r in rows:
        key = (r["phase"],r["role"],r["reason"])
        cell = reasons.setdefault(key,dict(phase=key[0],role=key[1],reason=key[2],calls=0,ns=0))
        cell["calls"]+=1
        cell["ns"]+=r["ns"]
    table(root/"by_role.csv",[dict(c,share_pct=round(c["ns"]*100/total,6))
                              for c in sorted(reasons.values(),key=lambda x:-x["ns"])])
    for key in ("name","ctas","order","grid","events"):
        print(key,[r[key] for r in checks])
    print("warps",sum(r["warps"] for r in checks),"CTAs",sum(r["ctas"] for r in checks))
    for r in timing[:3]:
        print(r)
    for r in stats:
        if r["scope"]!="decode" and r["origin"]!="template":
            print(r)


if __name__=="__main__":
    validate(*(Path(s).resolve() for s in sys.argv[1:]))
