"""Weighted coverage for archived Qwen3 launches. Never count a guessed template as complete."""
import json
import sqlite3
from collections import Counter, defaultdict

from v5ir.ir import Unsupported, require, fingerprint
from v5ir.tiles import ampere_template


def windows(root, length):
    dbpath = root/"gpu/launches.sqlite"
    with sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        names = dict(db.execute("select id,value from StringIds"))
        calls = {}
        tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        for kind in ("RUNTIME","DRIVER"):
            if "CUPTI_ACTIVITY_KIND_"+kind not in tables:
                continue
            for cid,t,thread in db.execute(f"select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_{kind}"):
                calls[cid] = min(calls.get(cid,(t,thread)),(t,thread))
        actual = defaultdict(list)
        for row in db.execute("select correlationId,start,end,shortName,gridX,gridY,gridZ,blockX,blockY,blockZ "
                              "from CUPTI_ACTIVITY_KIND_KERNEL"):
            cid,a,b,s,*xyz = row
            if cid in calls:
                t,thread = calls[cid]
                actual[thread].append((t,a,b,names[s],xyz))
        marks = list(db.execute("select start,end,globalTid,text,textId from NVTX_EVENTS where end>start"))
    cap = json.loads((root/"captured.json").read_text())
    reps = Counter()
    for begin,end,thread,label,idx in sorted(marks,key=lambda m:m[0]):
        label = label or names.get(idx,"")
        if not label.startswith(f"WB|{length}|"):
            continue
        _,_,phase,step = label.split("|")
        if phase=="D" and int(step)>2:
            continue
        phase = "prefill" if phase=="P" else "decode"
        reps[phase,step]+=1
        nodes = [n for n in cap[phase][str(length)]["nodes"] if n["kind"]=="KERNEL"]
        live = sorted((r for r in actual[thread] if begin<=r[0]<end),key=lambda x:x[1])
        require(len(live)==len(nodes), "unmatched NVTX window")
        for i,((_,a,b,name,xyz),node) in enumerate(zip(live,nodes)):
            require(node["grid"]+node["block"]==xyz and name==node["kernel"],
                    f"mismatched launch {i}: {name} vs {node['kernel']}")
            yield dict(tokens=length,phase=phase,step=step,repeat=reps[phase,step],index=i,
                       role=node["role"],kernel=name,ns=b-a),node
    require(len(reps)==3 and set(reps.values())=={3},"incomplete windows")


def classify(root,length,docs,templates,gate):
    for row,node in windows(root,length):
        name = row["kernel"]
        category, status, key = "uncovered","no converter",""
        if name in docs:
            doc,grid,key = docs[name]
            require(node["block"]==[32*doc["resources"]["num_warps"],1,1] and node["grid"]==grid,
                    "attention launch mismatch")
            category,status = "automatic","logical IR verified with controlled bindings"
        elif name.startswith("ampere_bf16"):
            role = node["role"]
            dims = dict(qkv=(6144,4096),oproj=(4096,4096),gate_up=(24576,4096),down=(4096,12288))
            if role in dims:
                try:
                    verified = (length==512 and row["phase"]=="prefill" and role=="gate_up"
                                and name==gate["name"] and all(node[k]==v for k,v in gate["resources"].items()))
                    doc = gate if verified else ampere_template(
                        node,length if row["phase"]=="prefill" else 1,*dims[role],order="grid")
                except Unsupported as exc:
                    status = str(exc)
                else:
                    key = fingerprint(doc)
                    templates.setdefault(key,doc)
                    status = ("trace checked CTA addresses; buffer release unresolved" if verified else
                              "candidate only; CTA order and pipeline unresolved")
            if node["grid"][2]>1:
                status = "Split-K accumulation or reduction unresolved"
        yield dict(**row,classification=category,reason=status,ir_sha256=key)


def summarize(rows):
    result = []
    for group in ("prefill","decode","all"):
        scope = [r for r in rows if group=="all" or r["phase"]==group]
        total = sum(r["ns"] for r in scope)
        for origin in ("automatic","template","trace","uncovered"):
            pick = [r for r in scope if r["classification"]==origin]
            ns = sum(r["ns"] for r in pick)
            result.append(dict(scope=group,origin=origin,launches=len(pick),total=len(scope),
                               launch_pct=round(100*len(pick)/len(scope),5),summed_ns=ns,
                               time_pct=round(100*ns/total,5),unique_kernels=len({r["kernel"] for r in pick})))
    return result
