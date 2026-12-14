"""Convert, validate and inspect one local dependency graph."""
import argparse
import json
from pathlib import Path

from .ir import fingerprint, require, validate
from .triton import convert
from .tilelang import from_script
from . import tile_plan
from .checker import Bound, Buffer, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="TTIR with TTGIR/metadata siblings, TileLang TIR or saved IR JSON")
    parser.add_argument("--out",type=Path,help="write converted IR")
    parser.add_argument("--binding",type=Path,help="grid and bindings, or the trace input binding")
    parser.add_argument("--cta",type=int,nargs=3,default=[0,0,0])
    parser.add_argument("--events",type=Path,help="write one bounded event list")
    args = parser.parse_args()
    p = args.input
    try:
        if p.suffix==".ttir":
            doc = convert(p)
        elif p.suffix==".tir":
            doc = from_script(p.read_text(),"external")
        else:
            doc = json.loads(p.read_text())
        plan = doc if doc["schema"] == tile_plan.SCHEMA else None
        if plan:
            tile_plan.validate(plan)
            doc = plan["kernel"]
        validate(doc)
        summary = dict(name=doc["name"],origin=doc["origin"],sha256=fingerprint(doc))
        if plan:
            summary.update(schedule_sha256=plan["digest"],partitions=plan["partitions"])
        if args.events and not args.binding:
            parser.error("--events requires --binding")
        if args.binding:
            cfg = json.loads(args.binding.read_text())
            if plan and "addresses" in cfg:
                m,n,k = plan["shape"]
                require(cfg["shape"]==plan["shape"] and cfg["dtype"]=="bf16" and
                        cfg["strides"]==[[k,1],[k,1],[n,1]] and "bindings" not in cfg,
                        "trace binding mismatch")
                bindings = {t:Buffer(base,count,allocation=t) for t,base,count in
                            zip("ABC",cfg["addresses"],[m*k,n*k,m*n],strict=True)}
                cfg.setdefault("grid",doc["resources"]["grid"])
            else:
                bindings = {k:Buffer(**v) if isinstance(v,dict) else v
                            for k,v in cfg["bindings"].items()}
            if plan:
                launch = dict(doc["resources"],kernel=doc["name"],grid=cfg["grid"])
                b = tile_plan.bind(plan,launch,plan["shape"],bindings)
                if args.cta[2] != 0:
                    parser.error("a scheduled output includes every z partition, specify x y 0")
                ev = tile_plan.events(plan,b,args.cta[:2])
            else:
                ev = Bound(doc,cfg["grid"],bindings).expand(args.cta)
            # Unit service only detects broken dependencies, not hardware latency.
            replay(ev,lambda e,t:[(0,e.nbytes,t+1)])
            summary.update(cta=args.cta, events=len(ev), logical_bytes=sum(e.nbytes for e in ev))
            if args.events:
                records = []
                for e in ev:
                    row = dict(id=e.id,kind=e.kind,op=e.fn,line=e.line,iteration=e.iteration,
                               deps=sorted(e.deps),work=e.work)
                    if e.tensor:
                        row.update(tensor=e.tensor,width=e.width,placement=e.buffer.placement,
                                   allocation=e.buffer.allocation or e.tensor,version=e.buffer.version,
                                   nbytes=e.nbytes,first_addresses=e.addresses[:8].tolist())
                    records.append(row)
                args.events.write_text(json.dumps(records,indent=2)+"\n")
        if args.out:
            args.out.write_text(json.dumps(plan or doc,indent=2,allow_nan=False)+"\n")
        print(json.dumps(summary))
    except (ValueError, KeyError, IndexError, TypeError, OSError, SyntaxError, AttributeError) as ex:
        parser.error(f"cannot bind or convert {p}: {ex}")


if __name__=="__main__":
    main()
