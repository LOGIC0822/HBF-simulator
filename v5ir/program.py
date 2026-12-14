"""Minimal serial Program for region-level publication across launches."""
from .ir import require
from .checker import replay


def serial_check(launches, returns, service=lambda e:1):
    """Each launch is (name, CTA event lists, set of intermediate allocation names).
    Publication is checked per byte and version, only for bounded debug inputs.
    """
    visible = set()
    clock, log = 0,[]
    for name, ctas, shared in launches:
        writes = set()
        last = clock
        reads = 0
        for events in ctas:
            times = replay(events,lambda e,t: [(a,n,r-clock) for a,n,r in returns(e,clock+t)],service)
            for e in events:
                last = max(last,clock+times[e.id][1])
                b = e.buffer
                if not b or b.allocation not in shared:
                    continue
                keys = {(b.allocation,b.version,int(a)+i) for a in e.addresses for i in range(e.width)}
                if e.kind=="STORE":
                    require(not keys.intersection(writes) and len(keys)==e.nbytes, "duplicate producer")
                    writes.update(keys)
                else:
                    require(keys.issubset(visible), "intermediate read before publication")
                    reads += e.nbytes
        visible.update(writes)
        log.append(dict(kernel=name, start=clock, end=last, published=len(writes), consumed=reads))
        clock = last
    return log
