"""Convert a BF16 narrow NVBit trace to a v5 execution plan."""
import argparse
import json
import lzma
from pathlib import Path
import subprocess

from .decode_gemm import CUTLASS, build, layout
from .import_gemm import header
from .ir import require


def convert(trace,binding,reader,out):
    launch=header(trace)
    depth,_,columns=layout(launch,binding["shape"])
    require(len(binding["addresses"])==3 and
            all(type(x) is int and x>0 and x%16==0 for x in binding["addresses"]),"unaligned addresses")
    out.mkdir(parents=True,exist_ok=False)
    prefix=out/"decode"
    cfg=[*launch["grid"][:2],binding["shape"][2],*binding["addresses"],depth,int(launch["kernel"]==CUTLASS),columns]
    if binding["shape"][0]!=1:
        cfg.append(binding["shape"][0])
    args=[str(reader.resolve()),str(prefix),*map(str,cfg)]
    with subprocess.Popen(["xz","-dc","--",str(trace)],stdout=subprocess.PIPE) as stream:
        try:
            result=subprocess.run(args,stdin=stream.stdout,stdout=subprocess.PIPE)
        finally:
            stream.stdout.close()
        require(result.returncode==0 and stream.wait()==0,"incomplete trace")
    meta=json.loads(result.stdout)
    meta.update(binding=binding,launch=launch,trace=str(trace.resolve()))
    (out/"decode.json").write_text(json.dumps(meta,indent=2)+"\n")
    plan,audit=build(prefix)
    for name,data in [("plan",plan),("audit",audit)]:
        (out/f"decode.{name}.json").write_text(json.dumps(data,indent=2)+"\n")
    return plan


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace",type=Path)
    cli.add_argument("binding",type=Path,help="shape, dtype, strides and tensor addresses")
    cli.add_argument("--reader",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True,help="new output directory")
    args=cli.parse_args()
    try:
        plan=convert(args.trace,json.loads(args.binding.read_text()),args.reader,args.out)
    except (ValueError,KeyError,IndexError,TypeError,OSError,lzma.LZMAError) as e:
        cli.error(str(e))
    print(json.dumps(dict(digest=plan["digest"],shape=plan["shape"])))


if __name__=="__main__":
    main()
