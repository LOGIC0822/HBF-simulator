"""Translate evidence into the common plan once, outside execution.

The three readers observe different instruction encodings. None of these
functions creates an event or assigns a timestamp.
"""
from .ir import fingerprint, require
from .tile_plan import SCHEMA, validate


def _plan(doc, shape, tile, raw, phase, *, cuts=None, groups=None, slices=1,
          batches=(), alignment=8, **evidence):
    bm,_,_,slots,_ = tile
    cuts = cuts or [0,shape[2]]
    prologue = [phase(q,i) for i,q in enumerate(raw["prologue"])]
    schedule = dict(hmma=raw.get("hmma",raw.get("hmma_per_step")), slots=slots,
                    prologue=prologue, steady=phase(raw["steady"],None),
                    slices=slices, adds=sum(batches))
    epilogue = dict(groups=groups or [list(range(min(bm,shape[0])))],
                    versioned=len(cuts)>2, prior_window=2, reduction=list(batches),
                    publish_after=int(bool(batches)))
    plan = dict(schema=SCHEMA, kernel=doc, shape=list(shape), tile=list(tile),
                partitions=cuts, order=doc["source"]["order"], output_alignment=alignment,
                schedule=schedule, epilogue=epilogue, **evidence)
    plan["digest"] = fingerprint(plan)
    validate(plan)
    return plan


def _read(at, after, tensor, index, rows):
    return dict(at=at, after=after, tensor=tensor, index=index, rows=list(rows))


def full(doc,shape,raw,errors):
    # Absolute positions in the prologue, relative in the repeating body.
    width = raw["stripe_rows"]
    gx,gy,_ = doc["resources"]["grid"]
    bm,bn = shape[0]//gy,shape[1]//gx
    weights = bn//width
    def phase(q,i):
        base = (i or 0)*raw["hmma_per_step"]
        reads = []
        for j,(at,after) in enumerate(zip(q["issue"],q["preceding_gates"],strict=True)):
            offset = (j if j<weights else j-weights)*width
            reads.append(_read(at-base,after-(i or 0),"B" if j<weights else "A",j,
                               range(offset,offset+width)))
        return dict(reads=reads,wait=q["wait"]-base,barrier=q["wait"]-base,
                    last=q["last_shared_read"]-base)
    return _plan(doc,shape,[bm,bn,64,raw["slots"],8],raw,phase,
                 cta_errors=errors,order_digest=raw["order_digest"])


def partitioned(doc,shape,raw,tile,cuts,groups):
    def phase(q,i):
        reads = []
        for at,after,t,band in q["reads"]:
            height = tile[1] if t=="B" else min(shape[0],tile[0])
            rows = range(band*32,min(height,(band+1)*32))
            reads.append(_read(at,after,t,band,rows))
        return dict(reads=reads,wait=q["wait"],barrier=q["barrier"],last=q["last"])
    return _plan(doc,shape,tile,raw,phase,cuts=cuts,groups=groups)


def single_row(doc,shape,raw):
    def phase(q,i):
        reads = [_read(at,after,t,j,rows) for j,(at,after,t,rows) in enumerate(q["issue"])]
        return dict(reads=reads,wait=q["wait"],barrier=q["barrier"],last=q["last"])
    # Each verified batch issues 8 additions per lane across four warps.
    columns = raw.get("columns",64)
    batches = [8*32*4]*(raw["adds"]//1024)
    return _plan(doc,shape,[64,columns,64,raw["slots"],4],raw,phase,
                 slices=raw["slices"],batches=batches,alignment=16)


def load_plan(plan):
    """Read prior frozen JSON without rewriting the archive."""
    if plan["schema"] == SCHEMA:
        return plan
    require(fingerprint({k:v for k,v in plan.items() if k!="digest"}) == plan["digest"],
            "altered archive")
    args = plan["kernel"],plan["shape"],plan["schedule"]
    if plan["schema"] == "v5.issue-evidence/1":
        return full(*args,plan["cta_errors"])
    if plan["schema"] == "v5.split-gemm/1":
        return partitioned(*args,plan["tile"],plan["partitions"],plan["result_groups"])
    require(plan["schema"] == "v5.decode-gemm/1", "unknown archive")
    return single_row(*args)
