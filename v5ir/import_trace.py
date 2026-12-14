"""Select a trace reader from the launch metadata and emit one v5 tile plan.

Run python -m v5ir.import_trace TRACE BINDING --readers DIR --out NEW_DIR.
The reader executables in DIR are named after tests/v5ir/read_*_trace.cpp.
"""
import argparse
import json
import lzma
from pathlib import Path

from . import import_decode_gemm, import_gemm, import_split_gemm
from .ir import require


def convert(trace, binding, readers, out):
    launch = import_gemm.header(trace)
    m,n,k = binding["shape"]
    require(all(type(v) is int and v>0 for v in (m,n,k))
            and binding["dtype"] == "bf16" and binding["strides"] == [[k,1],[k,1],[n,1]],
            "requires contiguous BF16 TN")
    require(len(binding["addresses"]) == 3 and
            all(type(a) is int and 0 < a and a % w == 0
                for a,w in zip(binding["addresses"],(16,16,8))), "invalid base addresses")
    # A single-row GEMM can itself be Split-K. Inspect z first. Each reader
    # independently checks the exact symbol, layout and instruction evidence.
    if launch["grid"][2] > 1:
        importer, name = import_split_gemm, "split"
    elif m in (1,2,3,4):
        importer, name = import_decode_gemm, "decode"
    else:
        importer, name = import_gemm, "gemm"
    reader = readers / ("read_"+name+"_trace")
    plan = importer.convert(trace,binding,reader,out)
    (out/"plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace",type=Path)
    cli.add_argument("binding",type=Path)
    cli.add_argument("--readers",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    try:
        plan = convert(args.trace,json.loads(args.binding.read_text()),args.readers,args.out)
    except (ValueError,KeyError,IndexError,TypeError,OSError,lzma.LZMAError) as exc:
        cli.error(str(exc))
    print(json.dumps({k:plan[k] for k in ("schema","digest","shape","tile","partitions","order")}))


if __name__ == "__main__":
    main()
