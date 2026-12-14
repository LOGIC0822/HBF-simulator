"""Trace-assisted serial Split-K. A plan stores no addresses or polling counts.

Only the epilogue of a successor waits for the matching tile's prior C version.
The checker treats STORE completion as visibility, not as device persistence.
"""
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import re

from .checker import Buffer
from . import trace_rules
from .tile_plan import bind, events
from .ir import require
from .tiles import infer_order, tn_kernel


def layout(launch, shape):
    m,n,k = shape
    match = re.fullmatch(r"ampere_bf16_s16816gemm_bf16_(\d+)x(\d+)_ldg8_f2f_stages_(\d+)x(\d+)_tn",
                         launch["kernel"])
    require(match is not None, "unrecognized implementation")
    bn,bm,bk,slots = map(int,match.groups())
    require((bm,bn,bk,slots) in ((128,256,64,3),(256,128,64,3),(64,128,32,6)),
            "unsupported specialization")
    nw = 4 if slots==6 else 8
    gx,gy,gz = launch["grid"]
    require(min(shape)>0 and 2<=gz<=4 and [gx,gy]==[n//bn,(m+bm-1)//bm] and
            n%bn==k%bk==0 and ((m==1) if nw==4 else m%bm==0) and
            launch["block"]==[nw*32,1,1] and launch["smem"]==(bm+bn)*bk*slots*2
            and launch["registers"]==(142 if nw==4 else 238),"unverified shape or launch")
    return bm,bn,bk,slots,nw


def _read(prefix, suffix):
    with Path(str(prefix)+"."+suffix+".csv").open() as f:
        yield from csv.DictReader(f)


def _program(ops,patterns,ids,shape,tile,steps,z):
    """Check full vector multiplicities for each distinct CTA-relative trace.

    h counts warp HMMA issues. Keep asynchronous waits and barriers distinct.
    Out-of-view lanes are counted separately only for the one-row specialization.
    """
    bm,bn,bk,depth,nw = tile
    m,n,k = shape
    per = bm*bn*bk//(nw*16*8*16)
    stop = steps*per
    seen = defaultdict(set)
    positions = {}
    raw = Counter()
    groups = defaultdict(set)
    control = None
    for w,key in enumerate(ids):
        commits = bars = 0
        last_read = [-1]*steps
        waits,ready = [],[]
        pending = False
        polled = published = fenced = False
        last_h = -1
        wrote = False
        for e,h,arg,base,mask,pattern in ops[key]:
            require(last_h<=h<=stop, "invalid compute progress")
            last_h = h
            if e=="G":
                commits+=1
            elif e=="W":
                require(not pending and commits-1-arg==len(waits), "unknown async dependency")
                waits.append(h)
                pending=True
            elif e=="B":
                if pending:
                    ready.append(h)
                    pending=False
                bars+=1
            elif e=="L":
                i=len(ready)-1
                require(i>=0 and (i==steps or arg==i%depth), "incorrect shared slot")
                if i<steps:
                    last_read[i]=h
            elif e in ("Q","P","F"):
                require(h==stop and not published, "premature handshake")
                if e=="Q":
                    require(z>0 and not polled and not wrote and base==0
                            and not any(patterns[pattern]), "wrong poll address")
                    polled=True
                elif e=="F":
                    require(w==0 and wrote and not fenced,"fence before store")
                    fenced=True
                else:
                    require(w==0 and fenced and base==0 and mask==1 and
                            patterns[pattern]==[0],"publication without fence")
                    published=True
            elif e in ("T","A","R","S"):
                copy = e in ("T","A")
                size = 16 if copy else 8
                inc = size//2
                require(not fenced and len(patterns[pattern])==mask.bit_count(), "invalid access")
                require(copy or (h==stop and (polled if z else e=="S")), "epilogue before acquire")
                if e=="S":
                    wrote=True
                if copy:
                    require(not pending and commits<steps and arg==commits%depth,"copy slot")
                else:
                    require(arg==size,"epilogue width")
                stride = k if copy else n
                height = bn if e=="T" else bm
                width = bk if copy else bn
                for delta in patterns[pattern]:
                    offset = base+delta
                    require(offset>=0 and offset%size==0, "misaligned vector")
                    row,col = divmod(offset//2,stride)
                    if copy:
                        col-=commits*bk
                    require(0<=row<height and 0<=col<=width-inc, "vector outside tile")
                    raw[e]+=size
                    if e!="T" and row>=m:
                        require(m==1 and e in ("A","R"),"unclassified row")
                        continue
                    if copy:
                        key2=(e,commits,row//32)
                        require(positions.setdefault(key2,(h,len(ready)))==(h,len(ready)),
                                "unequal warp issue positions")
                        key3=(e,commits)
                    else:
                        groups[e,bars].add(row)
                        key3=(e,0)
                    ordinal=row*width+col
                    require(ordinal not in seen[key3],"duplicate vector")
                    seen[key3].add(ordinal)
            else:
                raise ValueError(e)
        require(not pending and len(waits)==len(ready)==steps+1 and last_h==stop and
                polled==bool(z) and published==(w==0) and fenced==(w==0),
                "incomplete CTA handoff")
        current=(waits[:steps],ready[:steps],last_read)
        if control is None:
            control=current
        require(current==control, "different warp barriers")
    waits,ready,last_read=control
    for i in range(steps):
        for name,rows in (("T",bn),("A",min(bm,m))):
            require(len(seen[name,i])==rows*bk//8,"incomplete operand")
        require(waits[i]<=ready[i]<=last_read[i] and ready[i]<=i*per, "incorrect wait point")
    require(len(seen['S',0])==min(m,bm)*bn//4 and
            len(seen['R',0])==(min(m,bm)*bn//4 if z else 0),"incomplete result")
    # Recover row ranges of result groups separated by CTA barriers.
    stripes = {}
    for e in ("R","S"):
        stripes[e]=[sorted(rows) for (op_,_),rows in sorted(groups.items()) if op_==e]
    require(sorted(r for rows in stripes["S"] for r in rows)==list(range(min(m,bm)))
            and (not z or stripes["S"]==stripes["R"]),"unverified result grouping")
    # Retain only the prologue and a repeating iteration in relative coordinates.
    phases=[]
    for i in range(steps):
        reads=[]
        for name,rows in (("T",bn),("A",min(m,bm))):
            for band in range((rows+31)//32):
                at,gates=positions[name,i,band]
                require(gates<=i and at<=waits[i],"load after wait")
                if i>=depth:
                    old=i-depth
                    require(last_read[old]<=ready[old+1]<=at and gates>=old+2,"unsafe shared reuse")
                reads.append([at-i*per,gates-i,"B" if name=="T" else "A",band])
        phases.append(dict(reads=reads,wait=waits[i]-i*per,barrier=ready[i]-i*per,
                           last=last_read[i]-i*per))
    j=steps-1
    while j and phases[j-1]==phases[-1]:
        j-=1
    require(j+2<steps,"no steady operand schedule")
    return dict(prologue=phases[:j],steady=phases[-1],hmma=per),stripes["S"],dict(raw)


def build(prefix,launch,binding):
    shape=binding["shape"]
    m,n,k=shape
    tile=layout(launch,shape)
    bm,bn,bk,depth,nw=tile
    gx,gy,gz=launch["grid"]
    require(binding["dtype"]=="bf16" and binding["strides"]==[[k,1],[k,1],[n,1]],"layout")
    A,B,C=binding["addresses"]
    patterns={int(r["id"]):list(map(int,r["deltas"].split())) for r in _read(prefix,"patterns")}
    ops=defaultdict(list)
    for r in _read(prefix,"ops"):
        ops[int(r["signature"])].append((r["event"],*(int(r[f]) for f in
                                         ("h","arg","base","mask","pattern"))))
    rows={}
    for r in _read(prefix,"warps"):
        q={i:int(v) for i,v in r.items()}
        pid=tuple(q[i] for i in ("x","y","z","w"))
        require(pid not in rows and all(0<=i<r for i,r in zip(pid,(gx,gy,gz,nw))),"duplicate or bad PID")
        rows[pid]=q
    require(len(rows)==gx*gy*gz*nw,"missing CTA")
    first_flag=min(r["flag"] for r in rows.values())
    cuts=[(rows[0,0,z,0]["A"]-A)//2%k for z in range(gz)]+[k]
    require(cuts[0]==0 and all(lo<hi and lo%bk==hi%bk==0 for lo,hi in zip(cuts,cuts[1:])),
            "unknown K partition")
    coords={}
    profiles={}
    raw=Counter()
    for z,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        steps=(hi-lo)//bk
        for y in range(gy):
            for x in range(gx):
                ids=[]
                for w in range(nw):
                    r=rows[x,y,z,w]
                    i=(r["A"]-A)//(2*bm*k)
                    j=(r["B"]-B)//(2*bn*k)
                    require((r["A"],r["B"],r["C"],r["flag"])==
                            (A+2*(i*bm*k+lo),B+2*(j*bn*k+lo),C+2*(i*bm*n+j*bn),
                             first_flag+4*(i*gx+j)), "inconsistent tile or flag")
                    require(coords.setdefault((x,y),(i,j))==(i,j) and r["hmma"]*nw*16*8*16==bm*bn*(hi-lo) and
                            (r["polls"]>0)==(z>0),"unverified launch mapping")
                    ids.append(r["signature"])
                key=(tuple(ids),steps,bool(z))
                if key not in profiles:
                    profiles[key]=_program(ops,patterns,ids,shape,tile,steps,z)
                schedule,stripes,counts=profiles[key]
                raw.update(counts)
    require(all((s,g)==(schedule,stripes) for s,g,_ in profiles.values()),
            "unequal schedules or ambiguous mapping")
    order,_=infer_order(coords,gx,gy)
    source=dict(producer="Split-K trace",k_cuts=cuts,
                visibility="same output tile, version z after complete stores of z-1",
                assumptions=["BF16 TN contiguous", "grouped warp issue"],
                unresolved=["flag polling cost","traffic outside logical views"])
    doc=tn_kernel(launch,shape,tile,order,source=source,cuts=cuts)
    plan=trace_rules.partitioned(doc,shape,schedule,tile,cuts,stripes)
    audit=dict(ctas=gx*gy*gz,warps=len(rows),flag_addresses=gx*gy,
               poll_instructions=sum(r["polls"] for r in rows.values()),
               raw_bytes=raw,extra_A=raw["A"]-gx*m*k*2,extra_C=raw["R"]-(gz-1)*m*n*2)
    require(min(audit["extra_A"],audit["extra_C"])>=0,"lost data")
    bind(plan,launch,shape,dict(A=Buffer(A,m*k),B=Buffer(B,n*k),C=Buffer(C,m*n)))
    return plan,audit
