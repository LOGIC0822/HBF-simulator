"""A contiguous Qwen3-8B BF16 decoder stack, from first hidden input through the last MLP.

The compiler and the trace supply the principal kernels. Small fused vendor
kernels use declared logical templates with the captured launch resources.
These templates never supply a completion time or a path-dependent cost.
"""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np

from .attention import Capture, attention, resources, rmsnorm
from .checker import Event
from .ir import require
from .session import Session


class Tile:
    """Build ordinary v5 events for a logical template CTA."""
    def __init__(self, views):
        self.views, self.ops = views, []

    def access(self, name, offsets, after=None):
        buf,width = self.views[name]
        idx = len(self.ops)
        self.ops.append(Event(idx,"LOAD" if after is None else "STORE",
                              set() if after is None else set(after),(),0,
                              tensor=name,offsets=offsets.reshape(-1),buffer=buf,width=width))
        return idx

    def compute(self, work, after, kind="ELEMENTWISE", **fields):
        idx = len(self.ops)
        self.ops.append(Event(idx,kind,set(after),(),0,work=int(work),**fields))
        return idx


def partition(n, count, i):
    return np.arange(i*n//count,(i+1)*n//count,dtype=np.int64)


def paired_heads(total,count,j):
    # Four warps per CTA, two 128-element rows per warp, grid-stride loop.
    return np.concatenate([np.arange(i,min(i+8,total),dtype=np.int64)
                           for i in range(8*j,total,8*count)])


def row(ids, pitch, start, width):
    return ids[:,None]*pitch+start+np.arange(width)


def plan_names(n, phase):
    if phase=="decode":
        return dict(qkv="decode-qkv",oproj="decode-out",gate_up="split-k-gate",down="decode-down")
    if n==1536:
        return {r:"prefill-1536-"+r for r in ("qkv","oproj","gate_up","down")}
    require(n in (512,1024,2048),"missing prefill trace")
    return dict(qkv=f"gemm-ir-qkv{n}",gate_up=f"gemm-ir-gate{n}",
                oproj="split-k-out" if n==512 else f"gemm-ir-out{n}",
                down="split-k-down"+{512:"",1024:"1k",2048:"2k"}[n])


def layer(archive, compiler, plans, tokens, *, route="local", target="oproj",
          decode_steps=1, capacity=None, layers=1):
    """A single stream with persistent weights, KV, replica and L2 state."""
    return next(_stack(archive, compiler, plans, tokens, route=route, target=target,
                       decode_steps=decode_steps, capacity=capacity, layers=layers))


def _stack(archive, compiler, plans, tokens, *, route, target, decode_steps, capacity, layers, full=None):
    """Share decoder semantics between the stack regression and incremental Forward."""
    require(type(layers) is int and 1<=layers<=36,"expected 1..36 decoder layers")
    # Chunked prompts and captured batches can resume as single-row Decode.
    decode_only=full is not None and full.decode_only
    require(type(decode_steps) is int and 0<=decode_steps<=(2 if full is None else 32768) and
            (tokens in (512,1024,2048) or (full and (full.batch or decode_only or full.adaptive) and 0<tokens<=(32768 if full.batch or decode_only else 2048))),
            "unsupported capture")
    shared=full.shared if full else None
    s=shared.session if shared else Session(route,capacity=capacity,hardware=full.hardware if full else None)
    require(type(s.capacity) is int and s.capacity>=(0 if full else 4096) and s.capacity%4096==0,
            "invalid replica capacity")
    capture_tokens=512 if decode_only else tokens
    if full and full.adaptive and not decode_only:
        if full.batch and full.batch.size>1:
            capture_tokens=json.loads((archive/"batch.json").read_text())["tokens"]
        else:
            from .adaptive import covering_rows
            capture_tokens=covering_rows(tokens)
    cap=Capture(archive,capture_tokens)
    sizes = dict(qkv=6144*4096,oproj=4096*4096,gate_up=24576*4096,down=4096*12288)
    require(target in sizes,"unknown weight")
    def prefix(j):
        return f"L{j}." if layers>1 else ""

    # All HBF objects occupy one contiguous address prefix. Allocate the same
    # virtual intervals on local runs to make paired route comparisons valid.
    if full is None:
        selected=[s.allocate(prefix(j)+target+".weight",sizes[target],external=True,source=True)
                  for j in range(layers)]
    else:
        full.bind(s,cap,sizes,prefix,plans)
    persistent=shared.persistent if shared else []
    for j in range(0 if shared else layers):
        if full is None:
            weights = {target:selected[j]}
            for t,n in sizes.items():
                if t!=target:
                    weights[t]=s.allocate(prefix(j)+t+".weight",n,external=True)
        else:
            weights = {t:full.weights[j,t] for t in sizes}
        for t,n in [("norm1",4096),("norm2",4096),("qknorm",256)]:
            weights[t]=s.allocate(prefix(j)+t+".weight",n,external=True)
        if j==0:
            rope=s.allocate("rope.weight",(full.rope_capacity if full else tokens+decode_steps)*128,external=True)
        weights["rope"]=rope
        kv = [s.allocate(prefix(j)+t,(full.kv_capacity if full else tokens+decode_steps)*1024) for t in ("kv.k","kv.v")]
        persistent.append((weights,kv))

    plan_cache={}
    step_positions={}
    if full:
        full.persistent=persistent
        yield s  # persistent allocations are now fixed
    def step(i,j,previous):
        weights,kv=persistent[j]
        first=len(s.launches)
        phase = "prefill" if not i else "decode"
        label = ("prefill." if not i else f"decode{i}.")+prefix(j)
        paired=full is not None and full.batch is not None
        derived=not i and full is not None and full.prefill_plans is not None
        if derived:
            names=plan_names(full.derived["template_rows"],phase)
        elif paired:
            from .import_batch import decode_names
            names=decode_names(full.batch.size) if i else plan_names(full.m,phase)
        else:
            names=plan_names(tokens,phase)
        m=full.m if full else (tokens if not i else 1)
        past = 0 if not i else tokens+i-1

        def buf(key,width,external=False):
            # Down 仍是下一层归一化的输入，交替使用两块。残差在整个前向中保留。
            slot=None
            if full and key in ("qkv","packed_k","packed_v","attention","oproj","gate_up","silu","down"):
                slot=(key,j%2 if key=="down" else 0)
            return s.allocate(label+key,m*width,external=external,scratch=slot)

        def gemm(role,operand,n):
            if derived:
                plan_cache[names[role]]=full.prefill_plans[role]
            if names[role] not in plan_cache:
                plan_cache[names[role]]=json.loads((plans/(names[role]+".json")).read_text())
            plan=plan_cache[names[role]]
            if not derived:
                require(resources(cap.node(phase,role,j))==plan["kernel"]["resources"],"unmatched GEMM launch")
            out = buf(role,n)
            flags=full.initialize_split(j,role,label) if full else None
            if full:
                require((flags is not None)==(plan["kernel"]["resources"]["grid"][2]>1),
                        "Split-K initialization does not match launch")
            s.gemm(label+role,plan,operand,weights[role],out,flags=flags,rows=m if derived else None)
            require(s.launches[-1][0]["resources"]==resources(cap.node(phase,role,j)),"GEMM grid mismatch")
            return out

        def template(role,total,tensors,body,assign=partition,*,inplace=()):
            node = cap.node(phase,role,j)
            r = resources(node)
            views = {t:(v,s.objects[v.allocation][2]) for t,v in tensors.items()}
            num = math.prod(r["grid"])
            require(num<=total,"empty template CTA")
            if assign is paired_heads:
                require(math.prod(r["block"])==128 and 8*(num-1)<total,"half-warp grid mismatch")
            def ctas():
                for idx in range(num):
                    g = Tile(views)
                    body(g,assign(total,num,idx))
                    yield g.ops
            s.events(label+role,views,r,ctas(),dict(origin="template",symbol=node["kernel"],
                     mapping=assign.__name__,layout="QKV row pitch 6144" if role in
                     ("qknorm","rope","kv_store","kv_pack_k","kv_pack_v") else "controlled dense layout"),
                     inplace=inplace)

        def fused_norm(role,branch,carry,updated,normalized):
            node=cap.node(phase,role,j)
            require("fused_add_rmsnorm" in node["kernel"],"expected fused residual normalization")
            warps=math.prod(node["block"])//32
            def add_norm(g,ids):
                ix = row(ids,4096,0,4096)
                v = g.compute(ix.size,[g.access("X",ix),g.access("R",ix)])
                g.access("S",ix,[v])
                w = g.access("W",np.arange(4096))
                sq = g.compute(ix.size,[v])
                r = g.compute(4095*len(ids),[sq],"REDUCE",reduction_lanes=32,reduction_warps=warps)
                out = g.compute(2*ix.size+3*len(ids),[r,w])
                g.access("Y",ix,[out])
            template(role,m,dict(X=branch,R=carry,S=updated,W=weights[role],Y=normalized),add_norm,
                     inplace=("X","R") if carry is updated else ("X",))

        if previous is None:
            require(j==0,"missing decoder input")
            skip = full.hidden if full else buf("hidden",4096,True)
            a = buf("normalized",4096)
            if paired or derived:
                # Use the number of row blocks from this launch, including partially filled CTAs.
                def norm(g,ids):
                    ix=row(ids,4096,0,4096)
                    x=g.access("X",ix)
                    w=g.access("W",np.arange(4096))
                    sq=g.compute(ix.size,[x])
                    red=g.compute(4095*len(ids),[sq],"REDUCE",reduction_lanes=32,reduction_warps=4)
                    g.access("Y",ix,[g.compute(2*ix.size+3*len(ids),[red,w])])
                template("norm1",m,dict(X=skip,W=weights["norm1"],Y=a),norm)
            else:
                rmsnorm(s,compiler,label+"norm1",skip,weights["norm1"],a)
        else:
            # The last MLP and the post-attention residual are separate
            # producers. Their sum becomes the skip input for this layer.
            branch,carry=previous
            # FusedAddRMSNorm writes the sum to residual and the normalized
            # result to X. Both objects remain live until their next use.
            skip,a=carry,branch
            fused_norm("norm1",branch,carry,skip,a)
        packed = gemm("qkv",a,6144)
        # The captured half-warp QK norm and fused RoPE mutate Q and K
        # inside [token, Q(4096) | K(1024) | V(1024)]. Keep the row pitch
        # in both the template and the TTIR binding. V is never overwritten.
        require(cap.node(phase,"qknorm",j)["kernel"]=="fused_qknorm_half_warp" and
                cap.node(phase,"rope",j)["kernel"]=="fused_rope_kernel","unknown Q/K aliasing")
        pitch=6144
        q=replace(packed,count=(m-1)*pitch+4096)
        k=replace(packed,base=packed.base+2*4096,count=(m-1)*pitch+1024)
        def key_index(ids):
            return (ids//1024)*pitch+ids%1024
        if not j:
            step_positions[i]=full.positions if full else s.allocate(label+"positions",m,8,external=True,data=list(range(past,past+m)))
        positions=step_positions[i]

        def normalize(g,h):
            ids = row(h//40,6144,(h%40)[:,None]*128,128)
            v = g.access("X",ids)
            w = g.access("W",row((h%40>=32).astype(np.int64),128,0,128))
            sq = g.compute(128*len(h),[v])
            r = g.compute(127*len(h),[sq],"REDUCE",reduction_lanes=16)
            result = g.compute((3+256)*len(h),[r,w])
            g.access("Y",ids,[result])

        template("qknorm",40*m,dict(X=packed,W=weights["qknorm"],Y=packed),normalize,paired_heads,inplace=("X",))

        def rotate(g,h):
            v = g.access("X",row(h//40,pitch,(h%40)[:,None]*128,128))
            pos = g.access("P",h//40)
            time_index=(np.asarray(positions.data)[h//40] if paired else
                        past+(full.prefix if full else 0)+h//40)
            trig = g.access("T",row(time_index,128,0,128))
            g.ops[trig].deps.add(pos)
            result = g.compute(3*128*len(h),[v,trig])
            for t,start,width in [("Q",0,32),("K",32,8)]:
                ids = h[(h%40>=start)&(h%40<start+width)]
                if len(ids):
                    g.access(t,row(ids//40,pitch,((ids%40-start)*128)[:,None],128),[result])

        template("rope",40*m,dict(X=packed,P=positions,T=weights["rope"],Q=q,K=k),rotate,inplace=("X",))
        def v_index(ids):
            return (ids//1024)*6144+5120+ids%1024

        def store(g,ids):
            idx = g.access("I",np.unique(ids//1024))
            first = g.access("K",key_index(ids))
            second = g.access("V",v_index(ids))
            offsets=(full.scatter[ids//1024]*1024+ids%1024
                     if full and full.custom_slots else past*1024+ids)
            g.access("KB",offsets,[idx,first])
            g.access("VB",offsets,[idx,second])

        index=full.slot_buffer if full and full.custom_slots else positions
        template("kv_store",1024*m,dict(I=index,K=k,V=packed,KB=kv[0],VB=kv[1]),store)
        if not i:
            inputs = [buf("packed_k",1024),buf("packed_v",1024)]
            for t,src,dst in zip(("k","v"),(k,packed),inputs):
                def copy(g,ids):
                    a = g.access("X",key_index(ids) if t=="k" else v_index(ids))
                    g.access("Y",ids,[a])
                template("kv_pack_"+t,1024*m,dict(X=src,Y=dst),copy)
        else:
            extent=max(full.live_slots)+1 if full and full.custom_slots else past+1
            inputs = [replace(b,count=extent*1024) for b in kv]
        att = buf("attention",4096)
        if full:
            full.attend(j,label,q,inputs,att,pitch)
        else:
            attention(s,cap,label+"attention",phase,q,*inputs,att,layer_index=j,query_stride=pitch)
        projected = gemm("oproj",att,4096)
        # A stand-alone layer's external input cannot be updated in place.
        residual=buf("residual",4096) if s.objects[skip.allocation][3] else skip
        post=projected

        fused_norm("norm2",projected,skip,residual,post)
        gate = gemm("gate_up",post,24576)
        act = buf("silu",12288)
        def activate(g,ids):
            ix = (ids//12288)*24576+ids%12288
            up = g.access("G",ix+12288)
            arg = g.access("G",ix)
            exponent = g.compute(len(ix),[arg],fn="exp")
            silu = g.compute(3*len(ix),[arg,exponent])
            g.access("Y",ids,[g.compute(len(ix),[up,silu])])
        template("activation",m*12288,dict(G=gate,Y=act),activate)
        down=gemm("down",act,4096)

        # Do not silently skip a new role or bind a different layer's launch.
        mapping={"attention":"prefill_attention","attention.split":"decode_attention_tiles",
                 "attention.reduce":"decode_attention_reduce"}
        roles=[]
        for meta,_ in s.launches[first:]:
            if meta.get("kind")=="MEMSET":
                continue
            name=meta["kernel"][len(label):]
            role=mapping.get(name,name)
            roles.append(role)
            meta.update(phase=phase,step=i,layer=j,role=role)
        observed=[role for ph,idx,role in cap.nodes if (ph,idx)==(phase,j)]
        require(roles==observed,f"kernel sequence differs at {phase} layer {j}")
        return down,residual

    for ordinal in range(1+decode_steps):
        # A sequence can resume alone after another batch has advanced its state.
        i=full.next_step if full else ordinal
        previous=None
        if full:
            full.begin(i)
            yield "input"
        for j in range(layers):
            previous=step(i,j,previous)
            if full:
                yield j
        if full:
            full.finish(*previous)
            yield "output"
        step_positions.clear()
    if not full:
        yield s


def summarize(p,rows,out):
    """Segment the actual timeline without resetting any resource."""
    fields=("elapsed_fs","drained_fs","read_B","write_B","hbm_read_B","hbm_write_B",
            "hbf_read_B","hbf_submitted","replica_read_B","replica_write_B","lhb_read_B",
            "sm_joined_B","events")
    for split in (True,False):
        groups={}
        now=0
        for (m,_),row in zip(p.launches,rows,strict=True):
            key={k:m[k] for k in (("phase","step","layer") if split else ("phase","step"))}
            group=groups.setdefault(tuple(key.values()),dict(**key,start_fs=now,end_fs=0,
                kernels=0,**dict.fromkeys(fields,0)))
            for k in fields:
                group[k]+=row[k]
            now+=row["drained_fs"]
            group["end_fs"]=now
            group["kernels"]+=1
        with (out/("by_layer.csv" if split else "by_step.csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=next(iter(groups.values())).keys())
            writer.writeheader()
            writer.writerows(groups.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers",type=int,default=1,metavar="N",help="prefix of the decoder stack, 1..36")
    ap.add_argument("--plan-only",action="store_true",help="validate and export all bindings without execution")
    ap.add_argument("--worker",type=Path)
    for path in ("archive","compiler","plans","out"):
        ap.add_argument("--"+path,type=Path,required=True)
    ap.add_argument("--tokens",type=int,default=512,choices=(512,1024,2048))
    ap.add_argument("--route",default="local",choices=("local","direct","staged"))
    ap.add_argument("--target",default="oproj",choices=("qkv","oproj","gate_up","down"))
    ap.add_argument("--decode-steps",type=int,default=1,choices=(0,1,2))
    ap.add_argument("--capacity",type=int)
    ap.add_argument("--logged",type=int,default=0)
    args = vars(ap.parse_args())
    worker,out,logged = (args.pop(k) for k in ("worker","out","logged"))
    plan_only=args.pop("plan_only")
    if not plan_only and worker is None:
        ap.error("--worker is required for execution")
    start = time.monotonic()
    p = layer(**args)
    build_s = time.monotonic()-start
    result = dict(tokens=args["tokens"],route=p.route,target=args["target"],layers=args["layers"],
                  decode_steps=args["decode_steps"],capacity_B=p.capacity,kernels=len(p.launches),
                  generation_s=build_s,executed=not plan_only)
    if plan_only:
        p.prepare(out,logged=logged)
    else:
        rows=p.run(worker,out,logged=logged)
        summarize(p,rows,out)
        result.update(device_us=sum(r["drained_fs"] for r in rows)/1e9)
    result.update(total_s=time.monotonic()-start)
    (out/"layer.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    main()
