"""Trace-assisted narrow BF16 GEMMs. Hardware time is supplied by the caller."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from .checker import Buffer
from . import trace_rules
from .tile_plan import bind, events
from .ir import require
from .split_gemm import _read
from .tiles import tn_kernel


CUTLASS = "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE"


def symbol(launch):
    return launch.get("symbol",launch["kernel"])


def layout(launch,shape):
    m,n,k=shape
    gx,gy,gz=launch["grid"]
    name=symbol(launch)
    sliced=re.fullmatch(r"ampere_bf16_s16816gemm_bf16_(64|128)x64_sliced1x2_ldg8_f2f_stages_64x([56])_tn",name)
    if name=="ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn":
        require(m in (2,3,4) and n==128*gx*gy and gz==1 and 0<k<=65536 and k%64==0 and
                launch["block"]==[128,1,1] and launch["smem"]==73728 and launch["registers"]==158,
                "unsupported narrow launch")
        return 3,1,128
    require(sliced or name==CUTLASS,"unknown specialization")
    columns,depth = map(int,sliced.groups()) if sliced else (64,6)
    registers = {(64,1):97,(64,2):146,(128,2):234}
    parts = 2 if sliced else 1
    require((m==1 or (m in (2,3,4) and sliced and columns==64)) and n==columns*gx*gy and gz==1 and 0<k<=65536 and k%64==0
            and launch["block"]==[128,1,1] and launch["smem"]==depth*(columns+64)*128
            and launch["registers"]==registers[columns,parts] and (columns==64 or depth==6),"unsupported launch")
    return depth,parts,columns


def recover(prefix,shape,depth,parts,columns):
    """Check all relative vector addresses and infer the schedule once per implementation."""
    steps=shape[-1]//64
    m,n,k=shape
    # The 128x64 stage-3 kernel uses the same shared ring but no split reduction.
    ring=parts==2 or depth==3
    per=columns//2
    slot_size=(columns+64)*128
    stop=steps*per
    patterns={int(r["id"]):list(map(int,r["deltas"].split())) for r in _read(prefix,"patterns")}
    ops=defaultdict(list)
    for r in _read(prefix,"ops"):
        ops[int(r["warp"])].append((r["event"],*(int(r[x]) for x in
                                   ("pc","h","arg","width","base","mask","pattern"))))
    require(set(ops)==set(range(4)),"warp set")
    issue=defaultdict(set)
    seen=set()
    extra=adds=0
    control=None
    for w,seq in ops.items():
        group=0
        wait,ready=[],[]
        last=[-1]*steps
        pending=False
        tail=[]
        prev=-1
        for e,pc,h,arg,width,base,mask,pid in seq:
            require(prev<=h<=stop,"compute order")
            prev=h
            if h==stop:
                tail.append(e)
            if e=="G":
                group+=1
            elif e=="W":
                if h<stop:
                    require(not pending and group-1-arg==len(wait),"wait mismatch")
                    wait.append(h)
                    pending=True
            elif e=="B":
                if pending:
                    ready.append(h)
                    pending=False
            elif e=="L":
                q=len(ready)-1
                slot=arg//slot_size if ring else (arg//128)%depth
                require(0<=q<=steps and slot==q%depth,"invalid shared read")
                if q<steps:
                    last[q]=h
                    if parts==2:
                        require((arg%128)//64==w//2,"unexpected warp slice")
            elif e=="F":
                require(h==stop and arg==32,"unsupported arithmetic")
                adds+=arg
            elif e in ("U","D","X"):
                require(e!="X" or (parts==1 and h==0),"unverified shuffle")
            elif e in ("A","T","S"):
                store=e=="S"
                if store:
                    require(h==stop and width==(8 if ring else 16),"bad result")
                else:
                    slot=arg//slot_size if ring else (arg//128)%depth
                    require(not pending and group<steps and slot==group%depth and width==16,"copy order")
                require(len(patterns[pid])==mask.bit_count(),"lane mask")
                for delta in patterns[pid]:
                    byte=base+delta
                    require(byte>=0 and byte%width==0,"misaligned vector")
                    row,col=divmod(byte//2,n if store else k)
                    if store:
                        require(row<m and col+width//2<=columns,"store outside output")
                    else:
                        require(row<(columns if e=="T" else 64) and col//64==group,"wrong K panel")
                        if e=="A" and row>=m:
                            extra+=width
                            continue
                        issue[group,e,h,len(ready),pc].add(row)
                    require((e,byte) not in seen,"duplicate vector")
                    seen.add((e,byte))
            else:
                raise ValueError(e)
        require(len(wait)==len(ready)==steps+1 and not pending,"missing waits")
        # A sliced implementation writes two partial sums to shared memory before
        # adding them. Only the first exchange publishes the live rows.
        pattern="".join(tail)
        if parts==2:
            batch="U"*16+"B"+"D"*4+"B"+"F"*8
            require(pattern=="B"+batch+("S" if w%2<columns//64 and w//2<m else "")+batch*(columns//16-1),
                    "unknown sliced reduction")
        elif depth==3:
            batch="U"*16+"B"+"D"*4+"B"
            require(pattern=="B"+batch+("S"*((m+1)//2) if w<2 else "")+batch*3,"unknown output exchange")
        else:
            require(pattern.count("S")==int(w==0) and pattern.count("D")==8
                    and pattern.count("U")==16 and "F" not in pattern,"unknown output exchange")
        current=(wait[:steps],ready[:steps],last)
        if control is not None:
            require(control==current,"different warp controls")
        control=current
    totals=Counter(e for e,addr in seen)
    require(totals=={"A":m*k//8,"T":columns*k//8,"S":m*columns//(4 if ring else 8)}
            and adds==(parts-1)*64*columns,"incomplete tile")
    waits,bars,last=control
    panels=defaultdict(list)
    for (i,e,h,g,pc),rows in issue.items():
        require(g<=i and h<=waits[i],"input issued too late")
        if i>=depth:
            old=i-depth
            require(last[old]<=bars[old+1]<=h and g>=old+2,"overwritten input")
        panels[i].append([h-i*per,g-i,"A" if e=="A" else "B",sorted(rows)])
    phases=[]
    for i in range(steps):
        require(waits[i]<=bars[i]<=last[i] and bars[i]<=i*per,"invalid shared handoff")
        for t,size in (("A",m),("B",columns)):
            rows=sorted(r for _,_,name,rs in panels[i] if name==t for r in rs)
            require(rows==list(range(size)),"partial or duplicated operand row")
        phases.append(dict(issue=sorted(panels[i]),wait=waits[i]-i*per,
                           barrier=bars[i]-i*per,last=last[i]-i*per))
    begin=steps-1
    while begin and phases[begin-1]==phases[-1]:
        begin-=1
    require(begin+3<steps,"no reusable period")
    return dict(prologue=phases[:begin],steady=phases[-1],steps=steps,hmma=per,columns=columns,
                slots=depth,slices=parts,adds=adds),extra


def build(prefix):
    meta=json.loads(Path(str(prefix)+".json").read_text())
    data,launch=meta["binding"],meta["launch"]
    m,n,k=shape=data["shape"]
    depth,parts,columns=layout(launch,shape)
    gx,gy,_=launch["grid"]
    require(data["dtype"]=="bf16" and data["strides"]==[[k,1],[k,1],[n,1]]
            and meta["warps"]==gx*gy*4 and meta["hmma_per_warp"]==k*columns//128,"incompatible trace")
    coords=[tuple(int(r[j]) for j in ("x","y","column")) for r in _read(prefix,"map")]
    require(coords==[(x,y,x+y*gx) for y in range(gy) for x in range(gx)],"unclassified mapping")
    schedule,extra=recover(prefix,shape,depth,parts,columns)
    source=dict(producer="single-row trace" if m==1 else {2:"two-row trace",3:"three-row trace",4:"four-row trace"}[m],depth=depth,
                assumptions=["contiguous BF16 TN","aligned Warp progress"],
                unresolved=["out-of-view operand traffic","per-warp execution time"])
    doc=tn_kernel(launch,shape,[64,columns,64],"grid_linear",source=source,slices=parts)
    plan=trace_rules.single_row(doc,shape,schedule)
    bind(plan,launch,shape,{t:Buffer(a,count) for t,a,count in zip("ABC",data["addresses"],[m*k,n*k,m*n])})
    return plan,dict(ctas=gx*gy,warps=meta["warps"],unbound_A_bytes=extra*gx*gy,
                     A_bytes=gx*gy*m*k*2,B_bytes=n*k*2,C_bytes=m*n*2)
