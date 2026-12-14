"""Import new raw SM80 traces without looking up shape or role in a plan list.

Run after freezing the model. The names below identify collection order only.
A negative sample must be rejected rather than silently mapped to a full tile.
"""
import csv
from pathlib import Path
import sys
import time

import numpy as np

from verify_decode import compare, read, simulate
from v5ir.checker import Buffer
from v5ir.compact import TileGraph
from v5ir.import_gemm import header
from v5ir.import_trace import convert
from v5ir.ir import Unsupported, require
from v5ir.tile_plan import SCHEMA


def anchors(folder, data, plan):
    """Read independent first addresses from trace evidence, in elements."""
    m,n,k = data["shape"]
    bm,bn = plan["tile"][:2]
    out = {}
    if (folder/"split.warps.csv").exists():
        for r in csv.DictReader((folder/"split.warps.csv").read_text().splitlines()):
            if r["w"] == "0":
                key = tuple(int(r[i]) for i in ("x","y","z"))
                out[key] = [(int(r[t])-b)//2 for t,b in zip("ABC",data["addresses"])]
    else:
        path, = folder.glob("*.map.csv")
        for r in csv.DictReader(path.read_text().splitlines()):
            i,j = ((0,int(r["column"])) if "column" in r else (int(r["m_tile"]),int(r["n_tile"])))
            out[int(r["x"]),int(r["y"]),0] = [i*bm*k,j*bn*k,i*bm*n+j*bn]
    return out


def check_tile(ev,xy,p,starts):
    m,n,k = p["shape"]
    bm,bn,_,_,_ = p["tile"]
    cuts = p["partitions"]
    for z,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        selected = [e for e in ev if len(cuts)==2 or e.iteration[0]==z]
        require(sum(e.work for e in selected if e.kind=="MATMUL")==2*bm*bn*(hi-lo),
                "incorrect compute count")
        for t,height,width,base in zip("ABC",(min(bm,m),bn,min(bm,m)),(hi-lo,hi-lo,bn),
                                        starts[(*xy,z)]):
            stride = n if t=="C" else k
            expected = (base + np.arange(height)[:,None]*stride + np.arange(width)).ravel()
            for op in ("LOAD","STORE"):
                actual = [e.addresses-e.buffer.base for e in selected if e.kind==op and e.tensor==t]
                if (op=="STORE" and t!="C") or (op=="LOAD" and t=="C" and z==0):
                    require(not actual,"unexpected access")
                else:
                    require(actual and np.array_equal(np.sort(np.concatenate(actual)),expected*2),
                            "unexpected address or multiplicity")


def verify(folder,data,launch,plan):
    require(plan["schema"]==SCHEMA and plan==read(folder/"plan.json"),"serialization mismatch")
    m,n,k = data["shape"]
    bf = {t:Buffer(base,count,allocation=t) for t,base,count in
          zip("ABC",data["addresses"],(m*k,n*k,m*n))}
    g = TileGraph(plan,launch,bf)
    b = g.rebind(launch,bf)
    gx,gy,gz = launch["grid"]
    starts = anchors(folder,data,plan)
    require(len(starts)==gx*gy*gz,"incomplete grid")
    coords = sorted({(0,0),(gx//2,gy//2),(gx-1,gy-1)})
    n_events = 0
    for xy in coords:
        full = g.reference(b,xy)
        n_events += compare(full,g.events(b,xy))
        check_tile(full,xy,plan,starts)
    ev = g.events(b,coords[0])
    first = next(e.id for e in ev if e.tensor=="B")
    dot = next(e.id for e in ev if e.kind=="MATMUL")
    response = simulate(ev,first)[dot][0] - simulate(ev)[dot][0]
    require(response==300,"operand wait bypass")
    # Scan every output and each K partition for correct anchored addresses.
    # The logical byte checks include re-reads of earlier C versions.
    total = [0,0,0,0]
    for y in range(gy):
        for x in range(gx):
            initial = {}
            for e in g.events(b,(x,y)):
                if e.tensor:
                    z = e.iteration[0] if gz>1 else 0
                    key = (z,e.tensor)
                    start = e.offsets.shift + e.offsets.pattern.runs[0][0]
                    initial[key] = min(initial.get(key,start),start)
                    total["ABC".index(e.tensor)+int(e.kind=="STORE")] += e.nbytes
            for z in range(gz):
                require([initial[z,t] for t in "ABC"]==starts[x,y,z],"wrong translated tile")
    bm,bn = plan["tile"][:2]
    require(total==[2*m*k*(n//bn),2*n*k*((m+bm-1)//bm),2*m*n*(gz-1),2*m*n*gz],
            "grid byte count")
    extra = extra_c = 0
    for path in folder.glob("*.audit.json"):
        audit = read(path)
        extra = audit.get("unbound_A_bytes",audit.get("extra_A",0))
        extra_c = audit.get("extra_C",0)
    return dict(outputs=gx*gy,checked=len(coords),events=n_events,A=total[0],B=total[1],
                C_reads=total[2],C_writes=total[3],delay_response=response,
                unbound_A=extra,unbound_C=extra_c)


def main(root,out,readers,*names):
    sample = root/"sample"
    names = names or ["pref768","prefwide","down768","splitnew","d8192","dk8192","d5632","boundary"]
    listing, = (sample/"traces").glob("kernelslist*")
    items = listing.read_text().splitlines()
    # CUDA profiling encloses just the linear call. Between calls there are
    # untraced checks, initializations and warmups (see the stats file).
    groups = []
    previous = -1
    for item in items:
        kernel_id = int(item.split("-")[1])
        require(kernel_id > previous,"out of order launch")
        if not groups or kernel_id != previous+1:
            groups.append([])
        groups[-1].append(item)
        previous = kernel_id
    require(len(groups)==len(names),"cannot identify independent profiling windows")
    out.mkdir(exist_ok=False)
    rows = []
    for name,files in zip(names,groups):
        file = files[0]
        path = sample/"traces"/file
        data = read(sample/(name+".json"))
        require(data["case"]==name and data["same"],"capture mismatch")
        h = header(path)
        gx,gy,gz = h["grid"]
        row = dict(case=name,shape="x".join(map(str,data["shape"])),kernel=h["kernel"],
                   file=file,ctas=gx*gy*gz,gz=gz,expected="reject" if name in ("boundary","odd") else "probe")
        if len(files)>1:
            more = [header(sample/"traces"/item) for item in files[1:]]
            row.update(result="rejected",reason="multiple kernels in one linear operation",
                       file="|".join(files),kernel="|".join([h["kernel"],*[q["kernel"] for q in more]]),
                       ctas=row["ctas"]+sum(a*b*c for a,b,c in (q["grid"] for q in more)))
            rows.append(row)
            print(name,row["reason"],flush=True)
            continue
        begin = time.monotonic()
        print("import",name,h["kernel"],flush=True)
        try:
            plan = convert(path,data,readers,out/name)
        except Unsupported as exc:
            row.update(result="rejected",reason=str(exc))
            require(not (out/name/"plan.json").exists(),"partial plan accepted")
        else:
            require(name not in ("boundary","odd"),"unexpected unaligned shape support")
            row.update(result="passed",reason="",digest=plan["digest"],order=plan["order"],
                       cuts="/".join(map(str,plan["partitions"])),**verify(out/name,data,h,plan))
        row["elapsed_s"] = round(time.monotonic()-begin,3)
        print(name,row["result"],row["reason"],row["elapsed_s"],flush=True)
        rows.append(row)
    with (out/"holdout.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),*sys.argv[4:])
