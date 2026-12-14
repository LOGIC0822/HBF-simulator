"""Differential checks against the frozen pre-unification frontend.

Usage: PYTHONPATH=.:tests/v5ir python3 -B tests/v5ir/verify_unified.py RUN
RUN contains before/v5ir and sits beside the three original evidence folders.
"""
import json
from pathlib import Path
import sys

import numpy as np

from v5ir import trace_gemm, split_gemm, decode_gemm, tile_plan
from v5ir.compact import TileGraph
from v5ir.ir import require
from verify_decode import buffers, compare, read, simulate, table
from verify_split_gemm import experiment


def regenerate(folder, group, name, launch):
    prefix = folder / name
    if group == "gemm-ir":
        return trace_gemm.build(prefix,launch)
    if group == "decode":
        return decode_gemm.build(prefix)[0]
    old = folder.parent/"hbf-v5-gemm-ir-20261212"
    path = {"gate":old/"validation/gate1.json", "down":old/"holdout/down512.json",
            "out":folder/"samples/out512.json", "down1k":folder/"samples/down1024.json",
            "down2k":folder/"samples/down2048.json"}[name]
    return split_gemm.build(prefix,launch,read(path))[0]


def equal(old,new):
    require(len(old)==len(new),"event count changed")
    def signature(e):
        return (e.id,e.kind,e.line,e.iteration,e.tensor,e.fn,e.width,e.work,e.deps,
                None if not e.tensor else vars(e.buffer))
    for a,b in zip(old,new):
        require(signature(a)==signature(b),"event or dependency changed")
        if a.tensor:
            require(np.array_equal(a.addresses,b.addresses),"changed address order")
    first = next(e.id for e in new if e.tensor=="B")
    for delay in (None,first):
        require(simulate(old,delay)==simulate(new,delay),"timing mismatch")


def main(root,dest):
    sys.path.insert(0,str(root))
    from before.v5ir.compact import TileGraph as Prior
    from before.v5ir.checker import Buffer as PriorBuffer
    out = dest/"rebuilt"
    out.mkdir(exist_ok=True)
    rows,delays = [],[]
    for group in ("gemm-ir","split-k","decode"):
        folder = root.parent/f"hbf-v5-{group}-20261212"
        for f in sorted(folder.glob("*.plan.json")):
            name = f.name.split(".")[0]
            if name in ("repeat","original"):
                continue
            old = read(f)
            launch = dict(kernel=old["kernel"]["name"],**old["kernel"]["resources"])
            fresh = regenerate(folder,group,name,launch)
            path = out/f"{group}-{name}.json"
            path.write_text(json.dumps(fresh,indent=2)+"\n")
            plan = read(path)
            require(plan["schema"] == tile_plan.SCHEMA,"old schema")
            alloc = buffers(plan,"direct",3)
            prev = {k:PriorBuffer(**vars(v)) for k,v in alloc.items()}
            ref = Prior(old,launch,prev)
            b0 = ref.rebind(launch,prev)
            g = TileGraph(plan,launch,alloc)
            b = g.rebind(launch,alloc)
            archived = TileGraph(old,launch,alloc)
            ba = archived.rebind(launch,alloc)
            for xy in ((0,0),(min(2,g.gx-1),min(1,g.gy-1)),(g.gx-1,g.gy-1)):
                ev = g.reference(b,xy)
                equal(ref.reference(b0,xy),ev)
                compare(ev,g.events(b,xy))
                compare(ev,archived.events(ba,xy),False)
                rows.append(dict(family=group,name=name,x=xy[0],y=xy[1],events=len(ev),
                                 logical_bytes=sum(e.nbytes for e in ev),match=True))
            if group=="split-k":
                delays.extend(experiment(name,g.plan,g.events(b,(0,0)),g.events(b,xy)))
            print(group,name,len(ev),flush=True)
    table(dest/"differential.csv",rows)
    table(dest/"handoff.csv",delays)
    require(len(rows)==51 and sum(r["events"] for r in rows)==99777,"incomplete sample")
    print("all 17 plans matched")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[-1]).resolve())
