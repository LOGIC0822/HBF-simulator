"""Derive a row-specialized forward from checked Qwen3 dispatches.

Only the row axis varies. The template fixes the kernel family, Split-K cuts
and resource usage. The caller opts into this inference, which is recorded
separately from exact captured dispatches.
"""
import json
from dataclasses import replace
from pathlib import Path

from .attention import Capture
from .ir import require
from .runtime import compile_plan
from .tiles import coordinate


def ceildiv(n, w):
    return (n+w-1)//w


def covering_rows(n, choices=(512,1024,2048)):
    require(type(n) is int and 0<n<=2048,"expected 1..2048 input rows")
    # 513 行已经需要第 5 个行块，不能继续沿用仅覆盖 4 个行块的计划。
    return min(x for x in choices if x>=n)


def adapt_capture(cap,full,plans):
    """Retain width-specific metadata and gather kernels when changing GEMM families."""
    from .qwen_layer import plan_names
    layout=full.batch
    if layout and layout.step:
        return
    q=layout.queries if layout else [full.tokens]
    m=sum(q)
    width=len(q)
    cap.query_rows=m
    if layout and width>1:
        manifest=json.loads((plans.parent/"batch.json").read_text())
        from .import_batch import lengths_for
        template=lengths_for(manifest)
        source_rows=sum(template)
        if sorted(q)==sorted(template) and not layout.mixed:
            return
    else:
        source_rows=cap.tokens
        if m==source_rows:
            return
    rows=covering_rows(m,(512,1024,2048,source_rows))
    origin=cap
    if rows!=source_rows:
        require(layout is not None and full.shared is not None,"missing parent archive")
        origin=Capture(full.shared.archive,rows)
        plans=full.shared.plans
    names=plan_names(rows,"prefill")
    templates={role:json.loads((plans/(name+".json")).read_text()) for role,name in names.items()}
    ops=origin.capture["prefill"][str(origin.tokens)]["nodes"]
    init={(x["layer"],x["role"]):x for x in ops if x["role"].startswith("splitk_init:")}
    old=cap.capture["prefill"][str(cap.tokens)]
    updated=[]
    for pos,node in enumerate(old["nodes"]):
        role,j=node["role"],node["layer"]
        if role.startswith("splitk_init:"):
            continue
        if role in names:
            traced=origin.node("prefill",role,j)
            plan=templates[role]
            bm,bn=plan["tile"][:2]
            meta=plan["kernel"]
            require(plan["shape"][0]==rows and meta["name"]==traced["kernel"] and
                    all(traced[k]==v for k,v in meta["resources"].items()),"template launch mismatch")
            nx,_,nz=traced["grid"]
            ny=ceildiv(m,bm)
            flag=init.get((j,"splitk_init:"+role))
            require((flag is not None)==(nz>1),"template semaphore mismatch")
            if flag:
                updated.append(dict(flag,bytes=4*nx*ny))
            node=dict(traced,grid=[nx,ny,nz])
        elif pos==0:
            require(node["grid"][0]==5,"unsupported metadata packing")
            node=dict(node,grid=[5,ceildiv(m,256),1])
        elif role=="prefill_attention":
            node=dict(node,grid=[width,32,ceildiv(max(q),128)])
        elif role=="embedding":
            node=dict(node,grid=[m,*node["grid"][1:]])
        elif role in ("qknorm","rope"):
            node=dict(node,grid=[min(node["grid"][0],5*m),1,1])
        elif role in ("norm1","norm2","final_norm","kv_store"):
            node=dict(node,grid=[ceildiv(m,2),1,1])
        elif role in ("kv_pack_k","kv_pack_v","activation"):
            node=dict(node,grid=[m*(6 if role=="activation" else 2),1,1])
        updated.append(node)
        if j is not None and node["kind"]=="KERNEL":
            cap.nodes["prefill",j,role]=node
    old["nodes"]=updated
    full.derived=dict(rows=m,queries=q,template_rows=rows,template_width=width if origin is cap else 1,
                      dispatch="derived",mixed=bool(layout and layout.mixed))
    full.prefill_plans=templates


def bind_rows(plan,views,m):
    """Instantiate the captured CTA once. Only valid A/C rows reach memory."""
    graph,_,events,_=compile_plan(plan,"local",1)
    _,n,k=plan["shape"]
    require(0<m<=2048 and graph.order!="grid_linear" and
            n==graph.bn*graph.gx and graph.bm*graph.gy==plan["shape"][0],"unsupported row template")
    gx,gy=graph.gx,ceildiv(m,graph.bm)
    order=graph.order
    if isinstance(order,dict):
        order=dict(order,group_m=min(order["group_m"],gy))
    result=[]
    for idx in range(gx*gy):
        i,j=coordinate(order,idx%gx,idx//gx,gx,gy)
        require(0<=i<gy and 0<=j<gx,"derived tile out of range")
        result.append((2*i*graph.bm*k,2*j*graph.bn*k,2*(i*graph.bm*n+j*graph.bn)))
    require(len(set(result))==gx*gy,"aliased GEMM tiles")
    bound=[]
    for e in events:
        if e.tensor:
            buf=views[e.tensor]
            e=replace(e,buffer=replace(buf,version=buf.version+e.buffer.version))
        bound.append(e)
    return graph,views,bound,result
