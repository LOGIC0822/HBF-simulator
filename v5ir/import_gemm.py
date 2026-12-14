"""Generate a trace-assisted GEMM plan from one NVBit v5 text trace.

The tensor binding is a JSON object with dtype "bf16", shape [M,N,K],
addresses [A,B,C] (bytes), and strides [[K,1],[K,1],[N,1]] (elements).
The trace reader is built from tests/v5ir/read_gemm_trace.cpp.
"""
import argparse
import json
import lzma
from pathlib import Path
import subprocess

from .checker import Buffer
from .ir import require
from .trace_gemm import bind, build, layout


def header(path):
    with lzma.open(path, "rt") as src:
        fields = dict(src.readline().strip().split(" = ", 1) for _ in range(7))
    require(fields["-binary version"]=="80", "requires an SM80 trace")
    def xyz(key):
        return [int(s) for s in fields[key].strip("()").split(",")]
    return dict(kernel=fields["-kernel name"], grid=xyz("-grid dim"), block=xyz("-block dim"),
                registers=int(fields["-nregs"]), smem=int(fields["-shmem"]))


def convert(trace, binding, reader, output):
    launch = header(trace)
    m,n,k = binding["shape"]
    bm,bn = layout(launch)
    addresses = binding["addresses"]
    require(binding["dtype"]=="bf16" and binding["strides"]==[[k,1],[k,1],[n,1]],
            "requires contiguous BF16 TN operands")
    require(launch["grid"][2]==1, "Split-K would need a separate accumulation dependency")
    require(0<m and 0<n and 0<k<=65536 and k%64==0 and m%bm==n%bn==0 and
            launch["grid"]==[n//bn,m//bm,1] and launch["block"]==[256,1,1] and
            launch["registers"]==238 and launch["smem"]==147456, "unverified specialization")
    require(len(addresses)==3 and all(type(a) is int and a>0 and a%w==0
            for a,w in zip(addresses,[16,16,8])), "invalid operand addresses")
    buffers = {key:Buffer(a,size) for key,a,size in zip("ABC",addresses,[m*k,n*k,m*n])}
    output.mkdir(parents=True,exist_ok=False)
    prefix = output/"gemm"
    argv = [str(reader.resolve()), *map(str,[m,n,k,*addresses]), str(prefix),str(bn)]
    with subprocess.Popen(["xz","-dc","--",str(trace)],stdout=subprocess.PIPE) as stream:
        try:
            result = subprocess.run(argv, stdin=stream.stdout,stdout=subprocess.PIPE)
        finally:
            stream.stdout.close()
        require(result.returncode==0 and stream.wait()==0, "incomplete or unsupported trace")
    meta = json.loads(result.stdout)
    meta.update(shape=[m,n,k], addresses=addresses, source=str(trace.resolve()))
    def save(file, obj):
        (output/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    save("gemm.summary.json",meta)
    plan = build(prefix,launch)
    bind(plan,launch,[m,n,k],buffers)
    save("launch.json",launch)
    save("gemm.plan.json",plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path,help="one .trace.xz file")
    parser.add_argument("binding",type=Path,help="BF16 tensor binding JSON")
    parser.add_argument("--reader",required=True,type=Path,help="compiled C++ trace reader")
    parser.add_argument("--out",required=True,type=Path,help="new directory for evidence and plan")
    args = parser.parse_args()
    try:
        plan = convert(args.trace,json.loads(args.binding.read_text()),args.reader,args.out)
    except (ValueError,KeyError,IndexError,TypeError,OSError,lzma.LZMAError) as ex:
        parser.error(str(ex))
    print(json.dumps(dict(shape=plan["shape"],order=plan["kernel"]["source"]["order"],
                          slots=plan["schedule"]["slots"],digest=plan["digest"])))


if __name__=="__main__":
    main()
