"""Read every logical 32 B sector number in order, without merging repeats.

The return clock is a deterministic test function of those numbers.
There is deliberately no cache, queue or hardware timing estimate here.
"""
import csv
from pathlib import Path
from statistics import median
import sys
import time

from verify_decode import buffers,read,table
from v5ir.ir import require
from v5ir.checker import replay
from v5ir.compact import TileGraph,spans,View


def sectors(e):
    if isinstance(e.offsets,View):
        for begin,size in spans(e):
            require(begin%32==size%32==0,"non-sector-aligned span")
            yield from range(begin//32,(begin+size)//32)
    else:
        require(e.width==2 and e.nbytes%32==0,"unexpected vector")
        for start in e.addresses[::16]:
            yield int(start)//32


def run(ev):
    ledger=[]
    def visit(e):
        # Compare the entire ordered stream, not just its length or checksum.
        ids=tuple(sectors(e))
        require(32*len(ids)==e.nbytes,"lost sector")
        ledger.append((e.id,ids))
        return (sum(ids)^ids[0])%17
    def delivery(e,t):
        delay=visit(e)
        mid=e.nbytes//2
        return [(0,mid,t+8),(mid,e.nbytes-mid,t+8+delay)]
    def service(e):
        return 1+visit(e) if e.tensor else max(1,e.work//16384)
    return replay(ev,delivery,service),ledger


def benchmark(root,split,old):
    inputs={"decode":root,"split":split,"unsplit":old}
    rows,raw=[],[]
    for case in csv.DictReader((root/"benchmark.csv").read_text().splitlines()):
        family,name=case["family"],case["name"]
        plan=read(inputs[family]/f"{name}.plan.json")
        cfg=dict(kernel=plan["kernel"]["name"],**plan["kernel"]["resources"])
        bf=buffers(plan,"direct",1)
        g=TileGraph(plan,cfg,bf)
        b=g.rebind(cfg,bf)
        xy=(g.gx-1,g.gy-1)
        expected=run(g.reference(b,xy))
        require(run(g.events(b,xy))==expected,"address dependent replay")
        results={"reference":[],"compact":[]}
        for i in range(7):
            for mode,method in [("reference",g.reference),("compact",g.events)][::1 if i%2 else -1]:
                start=time.perf_counter_ns()
                ev=method(b,xy)
                got=run(ev)
                elapsed=(time.perf_counter_ns()-start)/1e6
                require(got==expected,"sector access or timing mismatch")
                results[mode].append(elapsed)
                raw.append(dict(family=family,name=name,iteration=i,mode=mode,ms=elapsed))
                del got,ev
        ref=median(results["reference"])
        compact=median(results["compact"])
        row=dict(family=family,name=name,sectors=sum(len(ids) for _,ids in expected[1]),
                 ref_ms=ref,compact_ms=compact,speedup=ref/compact)
        print(row,flush=True)
        rows.append(row)
    table(root/"sectors.csv",rows)
    table(root/"sector_samples.csv",raw)


if __name__=="__main__":
    benchmark(*(Path(x).resolve() for x in sys.argv[1:]))
