"""Import a single BF16 serial Split-K launch from a matching NVBit trace."""
import argparse
import json
import lzma
from pathlib import Path
import subprocess

from .import_gemm import header
from .ir import require
from .split_gemm import build,layout


def convert(trace,binding,reader,out):
    launch=header(trace)
    bm,bn,bk,_,nw=layout(launch,binding["shape"])
    out.mkdir(parents=True,exist_ok=False)
    prefix=out/"split"
    args=[str(reader.resolve()),str(prefix),*map(str,[*launch["grid"],nw,bm,bn,bk])]
    with subprocess.Popen(["xz","-dc","--",str(trace)],stdout=subprocess.PIPE) as p:
        try:
            status=subprocess.run(args,stdin=p.stdout,stdout=subprocess.PIPE)
        finally:
            p.stdout.close()
        require(status.returncode==0 and p.wait()==0,"incomplete trace")
    plan,audit=build(prefix,launch,binding)
    for name,value in [("scan",json.loads(status.stdout)),("launch",launch),
                       ("audit",audit),("plan",plan)]:
        (out/f"split.{name}.json").write_text(json.dumps(value,indent=2)+"\n")
    return plan


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace",type=Path)
    cli.add_argument("binding",type=Path,help="BF16 shape, strides and byte addresses")
    cli.add_argument("--reader",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path,help="new evidence directory")
    args=cli.parse_args()
    try:
        p=convert(args.trace,json.loads(args.binding.read_text()),args.reader,args.out)
    except (ValueError,KeyError,IndexError,TypeError,OSError,lzma.LZMAError) as exc:
        cli.error(str(exc))
    print(json.dumps({k:p[k] for k in ("shape","partitions","order","digest")}))


if __name__=="__main__":
    main()
