"""Reproduce the v5 semantic audit without the GPU, using captured inputs."""
import argparse
import csv
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import resource

import numpy as np

from v5ir.checker import Bound, Buffer, replay
from v5ir.ir import fingerprint, require, walk, Unsupported
from v5ir.program import serial_check
from v5ir.tilelang import from_script
from v5ir.triton import convert
from cases import attention, check_prefill, check_split, check_reduce, compiled, verify
from launch_coverage import classify, summarize
from gate_trace import verify_layout
from trace_check import compare


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def table(path, rows):
    with path.open("w",newline="") as f:
        csvout = csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def pids(grid):
    return product(*(range(d) for d in grid))


def check_matrix(b, pid, dims, transpose=False, swapped=False):
    m,n,k,bm,bn,bk = dims
    i,j,_ = pid
    if swapped:
        i,j = j,i
    r = np.arange(i*bm,min((i+1)*bm,m))
    s = np.arange(j*bn,min((j+1)*bn,n))
    events = b.expand(pid)
    verify(events,"A",r[:,None]*k+np.arange(k))
    verify(events,"B",s[:,None]*k+np.arange(k) if transpose else np.arange(k)[:,None]*n+s)
    verify(events,"C",r[:,None]*n+s)
    for e in events:
        if e.tensor in ("A","B"):
            u = e.iteration[0]*bk
            l = np.arange(u,min(k,u+bk))
            if e.tensor=="A":
                verify([e],"A",r[:,None]*k+l)
            else:
                verify([e],"B",s[:,None]*k+l if transpose else l[:,None]*n+s)
    dots = [e for e in events if e.kind=="MATMUL"]
    require(len(dots)==(k+bk-1)//bk and
            all(e.work==2*bm*bn*bk for e in dots),"dot work")
    require(all(a.id in b.deps for a,b in zip(dots,dots[1:])), "missing carry")
    return events


def on_time(e,t):
    return [(0,e.nbytes,t+1)]


def pipeline(b):
    cases = []
    for path, delay in (("local",1),("direct",9),("staged",5)):
        variant = Bound(b.doc,b.grid,dict(b.bind,B=replace(b.bind["B"],placement=path)))
        ev = variant.expand((0,0,0))

        def data(e,t):
            size = e.nbytes//2
            late = delay if e.tensor=="B" and e.iteration==(0,) else 1
            return [(size,e.nbytes-size,t+late),(0,size,t+1)]

        ts = replay(ev,data,lambda e:2 if e.kind=="MATMUL" else 1)
        dots = [ts[e.id] for e in ev if e.kind=="MATMUL"]
        loads = [ts[e.id][0] for e in ev if e.tensor=="B"]
        require(loads == [0,0,delay+2] and dots==[(delay+2*i,delay+2*i+2) for i in range(3)],
                f"ring {loads}, {dots}")
        for e in ev:
            cases.append(dict(binding=path,event=e.id,op=e.kind,tensor=e.tensor,iteration=str(e.iteration),
                              deps=sorted(e.deps),nbytes=e.nbytes,start=ts[e.id][0],end=ts[e.id][1]))
    return cases


def main(args):
    result = args.results
    compiler = args.compiler
    result.mkdir(parents=True,exist_ok=True)
    samples = []
    templates, coverage, stats, program = {}, [], [], []

    def record(tag,b,events,elapsed,source,group):
        info = b.doc
        enc = json.dumps(info,sort_keys=True,separators=(",",":"))
        write(result/(tag+".ir.json"),info)
        write(result/(tag+".binding.json"),dict(grid=b.grid,
               bindings={k:asdict(x) if isinstance(x,Buffer) else x for k,x in b.bind.items()}))
        count = nodes = reads = writes = dots = 0
        for es in events:
            count += 1
            nodes += len(es)
            replay(es,on_time)
            reads += sum(e.nbytes for e in es if e.kind=="LOAD")
            writes += sum(e.nbytes for e in es if e.kind=="STORE")
            dots += sum(e.work for e in es if e.kind=="MATMUL")
        samples.append(dict(case=tag,group=group,source=source,origin=info["origin"],sha256=fingerprint(info),
                            conversion_and_bind_ms=round(1000*elapsed,4),bytes=len(enc.encode()),
                            static_nodes=len(list(walk(info["body"]))),ctas=count,
                            events=nodes, read_bytes=reads,write_bytes=writes,dot_ops=dots))

    def make(doc, dims, grid):
        m,n,k = dims[:3]
        return Bound(doc,grid,dict(A=Buffer(1<<30,m*k),B=Buffer(2<<30,n*k),C=Buffer(3<<30,m*n)))

    for spec in json.loads((compiler/"inputs.json").read_text()):
        name = spec["name"]
        t = perf_counter()
        b = compiled(compiler,spec)
        elapsed = perf_counter()-t
        events = []
        for pid in pids(b.grid):
            if name.startswith("mm"):
                ev = check_matrix(b,pid,spec["dims"])
            else:
                n = spec["dims"][1]
                ev = b.expand(pid)
                for key in ("X","Y"):
                    verify(ev,key,pid[0]*n+np.arange(n))
                verify(ev,"W",np.arange(n))
                require(sum(e.kind=="REDUCE" for e in ev)==1, "row reduction")
                require(sum(e.work for e in ev if e.kind=="REDUCE")==2**(n-1).bit_length()-1,"sum work")
            events.append(ev)
        if name=="mm0":
            table(result/"delayed_load.csv",pipeline(b))
        record(name,b,events,elapsed,"Triton A100","development" if name.endswith("0") else "variant")

    for i,dims in enumerate([(128,128,96,64,64,32),(192,256,192,64,128,64)]):
        name = f"tile{i}"
        t = perf_counter()
        info = from_script((compiler/(name+".tir")).read_text(),"0.1.12")
        b = make(info,dims,info["resources"]["grid"])
        elapsed = perf_counter()-t
        require(json.loads((compiler/(name+".json")).read_text())==info,"offline TIR mismatch")
        events = [check_matrix(b,p,dims,swapped=True) for p in pids(b.grid)]
        record(name,b,events,elapsed,"TileLang TIR","variant" if i else "development")

    t = perf_counter()
    info = convert(args.archive/"r02_ir_dump-20261126/bf16_dense.ttir")
    dims = (2048,2048,2048,64,64,32)
    b = make(info,dims,[32,32,1])
    elapsed = perf_counter()-t
    ev = [check_matrix(b,p,dims,True) for p in [(0,0,0),(17,5,0),(31,31,0)]]
    record("bf16_dense",b,ev,elapsed,"Triton archive","sampled")
    a100 = args.archive/"hbf-v4-phase7-20261208/a100"
    launch = next(x for x in json.loads((a100/"t512/captured.json").read_text())["prefill"]["512"]["nodes"]
                  if x["role"]=="gate_up" and x["layer"]==0)
    evidence,gate = verify_layout(args.compiler.parent/"gate_oracle.npz",launch)
    write(result/"gate_mapping.json",evidence)
    print("checked Gate/Up",evidence,flush=True)
    for length in (512,1024,2048,259):
        root = args.archive/"hbf-v4-phase7-20261208/a100"/f"t{length if length!=259 else 2048}"
        docs = {}
        group = "development" if length==512 else "variant"
        prefix = 133 if length==259 else 0
        rev = length in (259,1024)
        splits = 3 if length==259 else 8
        t = perf_counter()
        b = attention(root,"_fwd_kernel",length,prefix=prefix,reverse=rev)
        elapsed = perf_counter()-t
        docs[b.doc["name"]] = (b.doc,b.grid,fingerprint(b.doc))
        def verified_ctas():
            for pid in pids(b.grid):
                es = b.expand(pid)
                check_prefill(es,pid,length,prefix,rev)
                yield es
        record(f"prefill{length}",b,verified_ctas(),elapsed,"A100 Triton + controlled binding",group)
        # The two historical Decode launches have the same implementation but
        # different effective lengths. These bindings exercise both possibilities.
        for step in (1,2):
            launches = []
            for j,name in enumerate(("_fwd_grouped_kernel_stage1","_fwd_kernel_stage2")):
                t = perf_counter()
                b = attention(root,name,length+step,splits,reverse=rev)
                elapsed = perf_counter()-t
                docs[name] = (b.doc,b.grid,fingerprint(b.doc))
                ev = []
                for pid in pids(b.grid):
                    es = b.expand(pid)
                    if j:
                        check_reduce(es,pid,length+step,splits)
                    else:
                        check_split(es,pid,length+step,splits,rev)
                    ev.append(es)
                record(f"decode{length}_{step}_{j+1}",b,ev,elapsed,"A100 Triton + controlled binding",group)
                launches.append((name,ev,{"partial","lse"}))
            log = serial_check(launches,on_time)
            require(log[0]["published"]==log[1]["consumed"]>0, "cross-kernel intermediate")
            program.append(dict(length=length,step=step,splits=splits,reverse=rev,events=log))
        if length!=259:
            coverage.extend(classify(root,length,docs,templates,gate))
        print("verified",length,flush=True)

    for key,doc in templates.items():
        grid = doc["resources"]["grid"]
        dims = (128*grid[1],256*grid[0],4096,128,256,64)
        b = make(doc,dims,grid)
        for pid in [(0,0,0),(grid[0]-1,grid[1]-1,0)]:
            check_matrix(b,pid,dims,transpose=True,swapped=True)
        write(result/("candidate-"+key[:12]+".json"),doc)

    table(result/"semantics.csv",samples)
    table(result/"launches.csv",coverage)
    table(result/"coverage.csv",summarize(coverage))
    write(result/"decode_publication.json",program)
    for name in ("512-p512","2048"):
        match = compare(args.archive/"qwen3-attention-trace-driven-20261130",name,root)
        require(not match["mismatched_ctas"],f"trace mismatch {name}")
        stats.append(match)
        print("compared",name,flush=True)
    write(result/"trace.json",stats)
    write(result/"cost.json",dict(wall_s=perf_counter()-args.start,
                                   max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("semantic cases",len(samples),"launches",len(coverage),"candidate templates",len(templates))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("archive","results","compiler"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.start = perf_counter()
    main(args)
