"""Compare CTA and object specific multisets to the independent NVBit packet capture."""
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np

from v5ir.ir import digest, require
from v5ir.triton import convert
from v5ir.checker import Buffer, Bound
from cases import attention

OBJECTS = ("Q_Extend","K_Extend","V_Extend","O_Extend","K_Buffer","V_Buffer",
           "qo_indptr","kv_indptr","kv_indices","stack")


def trace_ctas(path, tokens, past):
    with path.open("rb") as stream:
        def get(fmt):
            return struct.unpack(fmt,stream.read(struct.calcsize(fmt)))
        require(stream.read(21)==b"HBF-ATTENTION-WARP-1\0", "unsupported trace")
        require(get("<II")== (tokens,past),"trace dimensions")
        bounds = get("<10Q")
        get("<10Q")
        packets = []
        for _ in range(get("<I")[0]):
            obj, flags, n = get("<III")
            sectors = []
            for _ in range(n):
                a, size = get("<QQ")
                require(a+size<=bounds[obj] and not (a%32 or size%32), "packet")
                sectors.extend(range(a//32,(a+size)//32))
            packets.append((obj,flags&1,sectors))
        for cta in range(32*((tokens+127)//128)):
            c = {}
            for warp in range(8):
                n = get("<I")[0]
                ids = np.frombuffer(stream.read(16*n),dtype="<u4")[::4]
                for packet in ids:
                    obj,write,sectors = packets[packet]
                    c.setdefault((OBJECTS[obj],write),[]).extend(sectors)
            yield (0,cta%32,cta//32),c
        require(stream.read()==b"","trailing trace records")


def compare(trace, name, reference):
    directory = trace/"demand"/name
    info = json.loads((directory/"launch.json").read_text())
    path, = (trace/"triton").glob("*/_fwd_kernel.ttir")
    require(digest(path.with_suffix(".cubin").read_bytes())==info["cubin_sha256"], "cubin")
    n,p = info["tokens"],info["past"]
    initial = attention(reference,"_fwd_kernel",n,prefix=p)
    bindings = dict(initial.bind)
    for key, t in zip(OBJECTS,info["tensors"]):
        if not t["address"]:
            continue
        size = 1+sum((dim-1)*stride//t["element_bytes"]
                     for dim,stride in zip(t["shape"],t["strides_bytes"]))
        bindings[key] = Buffer(t["address"],size,bindings[key].data)
        if key in OBJECTS[:6]:
            stem = ("q","k","v","o","buf_k","buf_v")[OBJECTS.index(key)]
            for suffix,stride in zip(("bs","h"),t["strides_bytes"]):
                bindings[f"stride_{stem}{suffix}"] = stride//t["element_bytes"]
    b = Bound(convert(path),info["grid"],bindings)
    counts, extra, diff = Counter(),Counter(),Counter()
    for pid, packets in trace_ctas(directory/"demand.bin",n,p):
        ev = b.expand(pid)
        for key in OBJECTS[:6]:
            write = int(key=="O_Extend")
            require(not packets.get((key,1-write)), "direction")
            measured = np.sort(packets.get((key,write),[]))
            # Every active data tile here consists of aligned, full BF16 sectors.
            # Check all 16 elements, not just the unique base addresses.
            chunks = [e.offsets for e in ev if e.tensor==key and int(e.kind=="STORE")==write]
            actual = np.sort(np.concatenate(chunks)) if chunks else np.empty(0,dtype=int)
            if len(actual)!=16*len(measured) or not np.array_equal(
                    actual.reshape(-1,16),measured[:,None]*16+np.arange(16)):
                diff[key]+=1
            counts[key]+=len(measured)
        for (key,write), sectors in packets.items():
            if key in OBJECTS[6:]:
                extra[key+("_w" if write else "_r")]+=len(sectors)
    return dict(case=name, ctas=info["grid"][1]*info["grid"][2], input_sha256=info["cubin_sha256"],
                data_sectors=counts, mismatched_ctas=diff, outside_comparison=extra)
