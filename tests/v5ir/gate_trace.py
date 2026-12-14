"""Compact the archived 512-token Gate/Up trace. This is a test oracle only."""
from array import array
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np
from v5ir.ir import require


def capture(path,out):
    dtypes = np.dtype([("base","<u8"),("cta","<u2"),("warp","u1"),("pattern","<u2")])
    bases, ids, warps, pats = array("Q"), array("H"), array("B"), array("H")
    layouts, counts = {}, Counter()
    with subprocess.Popen(["xz","-dc",str(path)],stdout=subprocess.PIPE) as proc:
        name = proc.stdout.readline().decode().strip().split(" = ")[1]
        require(name=="ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn","symbol")
        for line in proc.stdout:
            if b" LDG" not in line and b" STG" not in line:
                continue
            f = line.split()
            if not int(f[5],16):
                continue
            code = f[7+int(f[6])]
            if code==b"LDGDEPBAR":
                counts["commit"]+=1
                continue
            require(code.startswith((b"LDGSTS.",b"STG.")) and f[5]==b"ffffffff", str(f[:10]))
            base = int(f[13],16)
            if base < 1<<32:
                counts["shared"]+=1
                continue
            require(f[12]==b"2" and len(f)==46 and f[11] in (b"8",b"16"),str(f[:16]))
            require((f[11]==b"8")==code.startswith(b"STG."),"width")
            layout = tuple(f[11:12]+f[14:-1])
            pats.append(layouts.setdefault(layout,len(layouts)))
            bases.append(base)
            ids.append(int(f[0])+96*int(f[1]))
            warps.append(int(f[3]))
            counts["load" if f[11]==b"16" else "store"]+=1
        require(proc.wait()==0,"trace decoder")
    packets = np.empty(len(ids),dtype=dtypes)
    for key,data in zip(dtypes.names,(bases,ids,warps,pats)):
        packets[key] = data
    np.savez_compressed(out/"gate_oracle.npz", packets=packets, layouts=np.array(list(layouts),dtype=np.int64))
    print(counts,len(layouts))
    require(counts["load"] == 384*8*64*12 and counts["store"] == 384*8*32, "packet count")



def verify_layout(oracle, node):
    """Check each K-step address multiset. Preserve warp ordering within the trace."""
    from v5ir.checker import Buffer, Bound
    from v5ir.tiles import ampere_template
    from v5ir.ir import fingerprint
    with np.load(oracle) as data:
        packets, layouts = data["packets"], data["layouts"]
    require(node["grid"]==[96,4,1] and len(layouts)==2, "trace specialization")
    groups = packets[np.argsort(packets["cta"],kind="stable")].reshape(384,-1)
    require(np.all(groups["cta"]==np.arange(384)[:,None]), "unbalanced CTA packets")
    widths = layouts[packets["pattern"],0]
    bases = packets["base"].astype(np.int64)
    a = int(bases[widths==16].min())
    b = int(bases[(widths==16) & (bases>=a+512*8192)].min())
    c = int(bases[widths==8].min())
    bind = dict(A=Buffer(a,512*4096),B=Buffer(b,24576*4096),C=Buffer(c,512*24576))
    info = ampere_template(node,512,24576,4096,order="m_first")
    corrected = Bound(info,node["grid"],bind)
    bad_grid = bad_map = byte_count = 0
    for idx,group in enumerate(groups):
        x,y = idx%96,idx//96
        sizes = layouts[group["pattern"],0]
        base = group["base"].astype(np.int64)
        for warp in range(8):
            demand = base[(group["warp"]==warp)&(sizes==16)]
            require(np.array_equal(demand%8192//128,np.repeat(np.arange(64),12)), "K traversal")
        events = corrected.expand((x,y,0))
        # Compare every byte vector per CTA and operand. Splitting by K step
        # follows uniquely from the row offset for contiguous K=4096.
        for key,mask,start,width in (("A",(sizes==16)&(base<b),a,16),
                                     ("B",(sizes==16)&(base>=b),b,16),("C",sizes==8,c,8)):
            delta = layouts[group["pattern"][mask],1:]
            addr = np.cumsum(np.column_stack((base[mask]-start,delta)),axis=1)
            truth = np.sort(addr.reshape(-1))
            blocks = [e for e in events if e.tensor==key]
            if key!="C":
                require(all((e.offsets%4096//64==e.iteration[0]).all() for e in blocks),"step offsets")
            predicted = np.concatenate([e.offsets for e in blocks])
            require(len(predicted)==len(truth)*width//2,"incorrect vector count")
            # Each trace vector covers width/2 consecutive BF16 elements.
            full = (truth[:,None]//2+np.arange(width//2)).ravel()
            if not np.array_equal(np.sort(predicted),full):
                bad_map += 1
            if key=="C":
                bad_grid += int(int(truth[0]) != 2*(y*128*24576+x*256))
            byte_count += len(truth)*width
    require(bad_map==0,"nonmatching CTA addresses")
    return dict(ctas=len(groups),logical_bytes=byte_count,old_grid_mismatches=bad_grid,
                corrected_mismatches=bad_map,warps=len(groups)*8,ir=fingerprint(info),
                first_cta={"M_tile":0,"N_tile":0},order="linear % grid_y, linear // grid_y"),info


if __name__=="__main__":
    capture(Path(sys.argv[1]),Path(sys.argv[2]))
