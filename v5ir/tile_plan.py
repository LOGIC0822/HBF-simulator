"""One executable schedule for regular, trace-verified BF16 TN tiles.

The kernel SSA supplies the actual lane addresses. A phase describes reads and
waits relative to the start of a K panel, in per-warp HMMA counts, never time.
Only the local replay engine decides when any of the resulting events completes.
"""
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .checker import Bound, Buffer, Event
from .ir import fingerprint, require
from .tiles import coordinate

SCHEMA = "v5.tile-plan/1"


def _rows(groups, count):
    require(groups and all(group and all(type(i) is int for i in group) for group in groups)
            and sorted(i for group in groups for i in group) == list(range(count)),
            "missing or duplicate row")


def _timeline(p, steps):
    """Order equal-position reads on the correct side of each wait.

    The gate count distinguishes copies before and after a wait even if no
    HMMA separates them. A slot cannot be reused until the barrier after
    its last shared-memory read. This is a dependency check, not a delay.
    """
    per, depth = p["hmma"], p["slots"]
    prologue = p["prologue"]
    require(len(prologue) < steps, "truncated pipeline")
    reads, waits = defaultdict(list), defaultdict(list)
    barriers, last = [], []
    for i in range(steps):
        q = prologue[i] if i < len(prologue) else p["steady"]
        base = i*per
        wait = base + q["wait"]
        barriers.append(base + q["barrier"])
        last.append(base + q["last"])
        require(0 <= wait <= barriers[i] <= base and barriers[i] <= last[i] <= steps*per,
                "invalid wait or shared read")
        waits[wait].append(i)
        for read in q["reads"]:
            pos, gates = base + read["at"], i + read["after"]
            require(0 <= pos <= wait and 0 <= gates <= i, "input outside issue window")
            if i >= depth:
                old = i - depth
                require(last[old] <= barriers[old+1] <= pos and gates >= old+2,
                        "slot reused before release")
            reads[pos].append((gates, i, read))

    progress = ready = 0
    for pos in sorted(set(reads) | set(waits) | {steps*per}):
        if pos > progress:
            require(pos <= ready*per, "compute before input")
            yield "dot", progress, pos
            progress = pos
        pending = reads[pos]
        j = 0
        for target in [*waits[pos], None]:
            while j < len(pending) and pending[j][0] == ready:
                _, step, read = pending[j]
                yield "read", step, read
                j += 1
            if target is not None:
                require(target == ready, "non-sequential wait")
                yield "wait", target, None
                ready += 1
        require(j == len(pending), "inconsistent gate count")
    require(ready == steps and progress == steps*per, "incomplete pipeline")


def validate(plan):
    require(plan["schema"] == SCHEMA and
            fingerprint({k:v for k,v in plan.items() if k != "digest"}) == plan["digest"],
            "unknown or altered tile plan")
    doc, p, end = plan["kernel"], plan["schedule"], plan["epilogue"]
    m,n,k = plan["shape"]
    bm,bn,bk,depth,nw = plan["tile"]
    gx,gy,gz = doc["resources"]["grid"]
    order = plan["order"]
    require(min(m,n,k,bm,bn,bk,nw) > 0 and depth >= 2 and depth == p["slots"]
            and plan["output_alignment"] in (8,16)
            and doc["resources"]["block"] == [nw*32,1,1]
            and order == doc["source"]["order"], "tile or launch mismatch")
    coordinate(order,0,0,gx,gy)
    require((m in (1,2,3,4) and m <= bm and n == bn*gx*gy) if order == "grid_linear" else
            ((m == bm*gy or (m == 1 and gy == 1)) and n == bn*gx), "nonuniform tile")
    cuts = plan["partitions"]
    require(len(cuts) == gz+1 and cuts[0] == 0 and cuts[-1] == k
            and all(type(i) is int and i % bk == 0 for i in cuts)
            and all(a < b for a,b in zip(cuts,cuts[1:]))
            and doc["source"].get("k_cuts", cuts) == cuts, "inconsistent K partitions")
    require(p["hmma"]*nw*16*8*16 == bm*bn*bk and p["slices"] in (1,2)
            and bk % p["slices"] == 0, "compute extent mismatch")
    for q in [*p["prologue"],p["steady"]]:
        require(all(r["tensor"] in ("A","B") for r in q["reads"]), "unknown operand")
        for tensor,height in (("A",min(m,bm)),("B",bn)):
            part = [r for r in q["reads"] if r["tensor"] == tensor]
            _rows([r["rows"] for r in part], height)
            require(len({r["index"] for r in part}) == len(part), "duplicate issue tag")
    for steps in {(b-a)//bk for a,b in zip(cuts,cuts[1:])}:
        for _ in _timeline(p, steps):
            pass
    _rows(end["groups"], min(m,bm))
    batches = end["reduction"]
    require(sum(batches) == p["adds"] == (p["slices"]-1)*bm*bn
            and all(type(i) is int and i > 0 for i in batches)
            and (1 <= end["publish_after"] <= len(batches) if batches
                 else end["publish_after"] == 0)
            and type(end["prior_window"]) is int and end["prior_window"] > 0 and end["versioned"] == (gz > 1),
            "invalid reduction or publication")
    require(all(doc["params"][t]["dtype"] == "bf16"
                and doc["params"][t]["elements"] == size
                for t,size in zip("ABC",(m*k,n*k,m*n))), "invalid operand extent")


def bind(plan, launch, shape, bindings):
    validate(plan)
    doc = plan["kernel"]
    require(list(shape) == plan["shape"] and launch.get("symbol",launch["kernel"]) == doc["name"]
            and all(launch[key] == value for key,value in doc["resources"].items()),
            "specialization mismatch")
    require(all(isinstance(bindings.get(t),Buffer) and bindings[t].base % width == 0
                for t,width in zip("ABC", (16,16,plan["output_alignment"])))
            and bindings["C"].placement == "local", "unaligned or read-only result")
    bound = Bound(doc,launch["grid"],bindings)
    bound.tile_digest = plan["digest"]
    return bound


def _operands(logical, start, steps, bk, slices):
    src = defaultdict(list)
    for e in logical:
        if e.kind == "LOAD" and e.tensor in ("A","B"):
            src[e.iteration[0]-start,e.tensor].append(e)
    require(len(src) == steps*2, "incomplete panel input")
    for (i,t), parts in src.items():
        require(0 <= i < steps and len(parts) == slices, "input slice count")
        width = bk//slices
        segments = [e.offsets.reshape(-1,width) if t == "A" else e.offsets.reshape(width,-1).T
                    for e in parts]
        # Warp slices have disjoint K columns of each source row.
        yield (i,t), (parts[0], segments[0] if slices == 1 else np.concatenate(segments,axis=1))


def _pipeline(out, src, p, steps, prefix, nw):
    frontier = set()
    inflight = defaultdict(set)
    for kind, i, arg in _timeline(p,steps):
        if kind == "dot":
            idx = len(out)
            out.append(Event(idx,"MATMUL",frontier.copy(),prefix+(i,arg),0,
                             work=(arg-i)*nw*2*16*8*16,fn="issue_interval"))
            frontier = {idx}
        elif kind == "read":
            e, tile = src[i,arg["tensor"]]
            offsets = tile[arg["rows"]].reshape(-1)
            idx = len(out)
            out.append(replace(e,id=idx,iteration=prefix+(i,arg["index"]),
                               deps=frontier.copy(),offsets=offsets))
            inflight[i].add(idx)
        else:
            require(inflight[i], "wait without input")
            frontier.update(inflight.pop(i))
    require(not inflight, "unconsumed input")
    return frontier


def _publish(out, logical, ready, end, z, visible, bn):
    stores = [e for e in logical if e.kind == "STORE"]
    prior = [e for e in logical if e.kind == "LOAD" and e.tensor == "C"]
    require(len(stores) == 1 and stores[0].tensor == "C" and len(prior) == int(z > 0),
            "inconsistent result dependency")
    c = stores[0]
    writes, adds = set(), []
    # The live rows may be ready before the remaining reduction batches retire.
    for batch in range(len(end["reduction"])+1):
        if batch:
            idx = len(out)
            out.append(Event(idx,"ELEMENTWISE",ready.copy(),(batch-1,),0,
                             work=end["reduction"][batch-1],fn="add"))
            ready = {idx}
        if batch != end["publish_after"]:
            continue
        for i,rows in enumerate(end["groups"]):
            it = (z,i) if end["versioned"] else c.iteration
            elements = c.offsets.reshape(-1,bn)[rows].reshape(-1)
            deps = ready.copy()
            if z:
                # Only C depends on the previous partition. A and B can start earlier.
                wait = ready | visible
                if i >= end["prior_window"]:
                    wait.add(adds[i-end["prior_window"]])
                idx = len(out)
                buf = replace(c.buffer,version=c.buffer.version+z)
                out.append(replace(prior[0],id=idx,deps=wait,iteration=it,
                                   offsets=elements,buffer=buf))
                adds.append(len(out))
                out.append(Event(len(out),"ELEMENTWISE",{idx},it,0,work=elements.size,fn="add"))
                deps = {adds[-1]}
            buf = replace(c.buffer,version=c.buffer.version+z+int(end["versioned"]))
            writes.add(len(out))
            out.append(replace(c,id=len(out),deps=deps,iteration=it,offsets=elements,buffer=buf))
    return writes


def events(plan, bound, xy):
    """One output tile, including every contributor to the same C version chain."""
    require(bound.doc is plan["kernel"] and getattr(bound,"tile_digest",None) == plan["digest"]
            and fingerprint({k:v for k,v in plan.items() if k!="digest"}) == plan["digest"],
            "wrong binding or altered plan")
    if len(xy) == 3:
        require(xy[2] == 0 and bound.grid[2] == 1, "use x,y for a partitioned output")
        xy = xy[:2]
    require(len(xy) == 2 and all(type(i) is int and 0 <= i < n for i,n in zip(xy,bound.grid)),
            "invalid tile")
    _,bn,bk,_,nw = plan["tile"]
    p, cuts = plan["schedule"], plan["partitions"]
    out, visible = [], set()
    for z,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        logical = bound.expand((*xy,z))
        steps = (hi-lo)//bk
        src = dict(_operands(logical,lo//bk,steps,bk,p["slices"]))
        first = len(out)
        ready = _pipeline(out,src,p,steps,(z,) if len(cuts)>2 else (),nw)
        visible = _publish(out,logical,ready,plan["epilogue"],z,visible,bn)
        produced = out[first:]
        require(sum(e.nbytes for e in produced) == sum(e.nbytes for e in logical)
                and sum(e.work for e in produced if e.kind == "MATMUL")
                == sum(e.work for e in logical if e.kind == "MATMUL"), "lost bytes or compute")
    return out
