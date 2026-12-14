"""Lower compiler-generated local traffic into ordinary, addressable IR events."""
from dataclasses import replace
from math import prod

import numpy as np

from .checker import Event
from .ir import require


# Offline SASS profile for the SM80 BF16 Attention implementation. The cubin
# and TTIR must both match. Changing the prompt length alone is harmless.
PREFILL = (
    "dcef7d67ee724036985df35968c34afafce082c0acc83dec4c08975e4be80bb5",
    "7663fe5daf0c703c63c6bb1833dfa791b24c1456ba818f20ab3d6cd3ccf1bd63",
)
# B=2 编译签名不同，但 .text._fwd_kernel 二进制与 B=1 完全一致。
PREFILL_PAIR = (
    "716521d43bb0590a84cbbebddfe2ab34033c9bdedf3e3a4fb63ac9f51156d1b8",
    "fceaeb1a2762b6bb92823f667a84d69a43296ef75b97ef4ad98839e5247015de",
)
STACK = "cta_stack"
THREADS = 256
WORDS = 28  # 112 bytes per thread
FRAME = THREADS * WORDS


class SpillFrames:
    """One private, word-interleaved frame per CTA in this launch.

    SASS stores 18 words before the prefix branch. Two are reloaded and
    overwritten as part of the 12-word loop frame. The other 16 live until
    the epilogue. Keep the exact repeated stores, even for a warm sector.
    """
    def __init__(self, session, name, resources, cubin):
        count = prod(resources["grid"])
        require(prod(resources["block"]) == THREADS and resources["registers"] == 255,
                "incompatible spill profile")
        self.buffer = session.allocate(name+".stack", count*FRAME, 4, scratch="attention.stack")
        self.info = dict(cubin=cubin, frame_B=FRAME*4, frames=count,
                         read_B=0, write_B=0, forwarded_B=0)
        self.forward = session.policy.spills == "scheduled"
        self.words = np.arange(FRAME, dtype=np.int64)

    def lower(self, cta, ops):
        # The control and Q loads may proceed in parallel with the first
        # spills. The prefix loop (if present) precedes the reuse of words 2:4.
        # When a shorter sequence has no query tile at this z, the kernel
        # exits just after its four boundary loads. It never spills a tile.
        if len(ops)==4 and all(e.kind=="LOAD" for e in ops) and [e.tensor for e in ops]==[
                "qo_indptr","qo_indptr","kv_indptr","kv_indptr"]:
            return ops
        groups = [e for e in ops if e.tensor == "K_Extend"]
        dots = [e for e in ops if e.kind == "MATMUL"]
        out = [e for e in ops if e.tensor == "O_Extend"]
        require(groups and len(out)==1 and out[0].kind=="STORE" and len(dots)>=2*len(groups),
                "unrecognized attention loop")
        extra = []
        base = cta * FRAME
        def access(kind, first, stop, deps=()):
            require(0 <= first < stop <= WORDS, "local range outside frame")
            offsets = base + self.words[first*THREADS:stop*THREADS]
            e = Event(len(ops)+len(extra), kind, set(deps), (), 0, tensor=STACK,
                      buffer=self.buffer, offsets=offsets, width=4)
            self.info["write_B" if kind=="STORE" else "read_B"] += e.nbytes
            extra.append(e)
            return e.id

        keep = access("STORE", 12, 28)
        short = access("STORE", 2, 4)
        prefix = dots[:-2*len(groups)]
        reload = access("LOAD", 2, 4, [short] + [e.id for e in prefix[-1:]])
        loop = access("STORE", 0, 12, [reload])
        # A store followed immediately by the first reload can forward on
        # the SM. Later iterations use L2 and inherit the prior loop fence.
        updates = {}
        for j, k in enumerate(groups):
            dot = dots[-2*(len(groups)-j)]
            require(k.id in dot.deps, "unrecognized QK dependency")
            if not j and self.forward:
                self.info["forwarded_B"] += 12*THREADS*4
                dep = loop
            else:
                dep = access("LOAD", 0, 12, k.deps | {loop})
            updates[dot.id] = dep
        updates[out[0].id] = access("LOAD", 12, 28, [keep, dots[-1].id])
        return [replace(e, deps=e.deps | {updates[e.id]}) if e.id in updates else e
                for e in ops] + extra

