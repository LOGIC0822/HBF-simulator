"""Offline binding and issue evidence for a verified family of precompiled GEMMs.

The trace is used once to compile a shape-bound plan. The checker uses the
existing Event/replay contract and has no clock or latency model of its own.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from . import trace_rules
from .tile_plan import bind, events
from .ir import digest, require
from .tiles import infer_order, tn_kernel


def mapping(path,gx,gy):
    """Use every physical CTA, rejecting duplicates, holes and unknown swizzles."""
    coords = {}
    for r in csv.DictReader(path.read_text().splitlines()):
        x,y,i,j = (int(r[k]) for k in ("x","y","m_tile","n_tile"))
        require(0<=x<gx and 0<=y<gy and (x,y) not in coords, "invalid physical CTA")
        require(0<=i<gy and 0<=j<gx,"invalid output tile")
        coords[x,y] = (i,j)
    return infer_order(coords,gx,gy)


def layout(launch):
    match=re.fullmatch(r"ampere_bf16_s16816gemm_bf16_(256x128|128x256)_ldg8_f2f_stages_64x3_tn",
                       launch["kernel"])
    require(match, "unsupported full tile")
    bn,bm=map(int,match[1].split("x"))
    return bm,bn


def schedule(path,steps,hmma,bm,bn):
    """Derive copy boundaries, consumption barriers and last observed shared reads.

    h is an instruction count within a warp, never a timestamp. The source
    reader has proved that all warps have the same normalized event order.
    """
    slots,reads,gates = {},defaultdict(list),[]
    copies = defaultdict(list)
    consumed = -1
    pending = None
    commits = 0
    stores = 0
    last_h = 0
    for r in csv.DictReader(path.read_text().splitlines()):
        e=r["event"]
        k,slot,h = map(int,(r["index"],r["slot"],r["hmma_before"]))
        require(last_h<=h<=hmma, "out-of-order compute")
        last_h=h
        if e in ("A","T"):
            require(k==commits and k<steps and slots.setdefault(k,slot)==slot,"split copy group")
            copies[k].append(("A" if e=="A" else "B",h,len(gates)))
        elif e=="G":
            commits+=1
        elif e=="W":
            require(pending is None and k>=0, "nested asynchronous wait")
            pending = commits-k-1
        elif e=="B":
            if pending is None:
                require(consumed>=steps-1,"unclassified barrier")
                continue
            require(pending==consumed+1,"wait and data group disagree")
            consumed = pending
            pending = None
            if consumed<steps:
                gates.append(h)
        elif e=="L":
            if 0<=consumed<steps:
                require(slot==slots[consumed], "incorrect shared slot")
                reads[consumed].append(h)
            else:
                require(consumed==steps,"unclassified shared read")
        elif e=="S":
            require(h==hmma and consumed>=steps-1,"premature output")
            stores+=1
        else:
            raise ValueError(e)
    require(pending is None and len(gates)==steps and len(slots)==steps and stores==32,
            "incomplete copy or epilogue")
    depth=len(set(slots.values()))
    require(depth>1 and hmma%steps==0, "invalid pipeline")
    per=hmma//steps
    # All offsets within one K panel were independently checked by the reader.
    phases=[]
    for k in range(steps):
        require(slots[k]==k%depth and len(reads[k])==32, "slot cycle or shared reads")
        require(gates[k]<=reads[k][0]<=reads[k][-1] and gates[k]<=k*per, "late gate")
        require([a for a,h,g in copies[k]]==["B"]*(bn//32)+["A"]*(bm//32),"operand order")
        require(all(g<=k for a,h,g in copies[k]),"load waits on itself")
        if k>=depth:
            old=k-depth
            require(reads[old][-1] <= gates[old+1] <= copies[k][0][1]
                    and copies[k][0][2]>=old+2,"reuse without a separating barrier")
        phases.append(dict(issue=[h for _,h,_ in copies[k]], preceding_gates=[g for _,h,g in copies[k]],
                           wait=gates[k], last_shared_read=reads[k][-1]))
    # Compress recurring panels as offsets from the current K panel's base.
    def relative(k):
        p=phases[k]
        return dict(issue=[x-k*per for x in p["issue"]],
                    preceding_gates=[x-k for x in p["preceding_gates"]],
                    wait=p["wait"]-k*per,last_shared_read=p["last_shared_read"]-k*per)
    steady=relative(steps-1)
    begin=steps-1
    while begin and relative(begin-1)==steady:
        begin-=1
    require(begin+2<steps,"no repeatable body")
    return dict(slots=depth,hmma_per_step=per,steps=steps,
                prologue=phases[:begin],steady=steady,order_digest=digest(path.read_bytes()),
                unit="warp HMMA issue count; all warps grouped",stripe_rows=32)


def build(prefix,launch):
    base=Path(prefix)
    meta=json.loads(base.with_suffix(".summary.json").read_text())
    m,n,k=meta["shape"]
    gx,gy,gz=launch["grid"]
    bm,bn=layout(launch)
    require(launch["block"]==[256,1,1] and gz==1 and gx*gy==meta["ctas"] and
            gx*bn==n and gy*bm==m and 0<k<=65536 and k%64==0 and meta["stripe_rows"]==32 and
            launch["smem"]==147456 and launch["registers"]==238 and
            meta["order_mismatches"]==0 and meta["warps"]==gx*gy*8 and
            meta["hmma_per_warp"]==2*k, "unverified specialization")
    coords=base.with_suffix(".map.csv")
    order,errors=mapping(coords,gx,gy)
    timing=schedule(base.with_suffix(".order.csv"),k//64,meta["hmma_per_warp"],bm,bn)
    require(timing["slots"]==3,"unexpected kernel or pipeline")
    source=dict(producer="full-tile trace",layout="TN",placement="runtime",
                mapping_hash=digest(coords.read_bytes()),
                assumptions=["full BF16 TN tiles","grouped Warp issue positions"],
                unresolved=["per-warp timing","physical lifetime after last shared read"])
    doc=tn_kernel(launch,[m,n,k],[bm,bn,64],order,source=source)
    return trace_rules.full(doc,[m,n,k],timing,errors)
