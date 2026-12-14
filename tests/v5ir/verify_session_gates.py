"""A fixed 192 MiB Gate/Up weight, cold prefill then warm decode."""
from pathlib import Path
import argparse
import json

from v5ir.session import Session


def gates(plans,route):
    s=Session(route,capacity=192<<20)
    w=s.allocate("W",24576*4096,external=True,source=True)
    for name,plan,m in [("prefill","gemm-ir-gate512",512),("decode","split-k-gate",1)]:
        a=s.allocate(name+".x",m*4096,external=True)
        c=s.allocate(name+".c",m*24576)
        s.gemm(name,json.loads((plans/(plan+".json")).read_text()),a,w,c)
    return s


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("plans",type=Path)
    ap.add_argument("worker",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("route",choices=["local","direct","staged"])
    args=ap.parse_args()
    rows=gates(args.plans,args.route).run(args.worker,args.out,logged=1)
    for r in rows:
        print(r["pass"],r["elapsed_fs"]/1e9,r["hbf_submitted"],r["hbf_read_B"])
    if args.route!="local":
        assert [x["hbf_submitted"] for x in rows]==[49152,0]
        assert sum(x["replica_write_B"] for x in rows)==(192<<20 if args.route=="staged" else 0)
