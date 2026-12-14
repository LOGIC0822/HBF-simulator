"""Bounded local semantics for a few CTAs. No fitted latency or GPU resource model."""
from dataclasses import dataclass
from math import prod
import heapq

import numpy as np

from .ir import Unsupported, require, validate, walk

WIDTH = {"i32":4, "i64":8, "f32":4, "bf16":2, "f16":2}
CMP = {"eq":np.equal, "ne":np.not_equal, "slt":np.less, "sgt":np.greater,
       "sle":np.less_equal, "sge":np.greater_equal}
BINARY = {"add":np.add, "mul":np.multiply, "sub":np.subtract, "min":np.minimum, "and":np.bitwise_and}


@dataclass(frozen=True)
class Buffer:
    base: int
    count: int
    data: object = None      # Only index arrays need actual values.
    placement: str = "local"
    version: int = 0
    allocation: str = ""


@dataclass(frozen=True)
class Value:
    value: object = None
    deps: frozenset = frozenset()
    ptr: str = ""
    shape: tuple = ()


@dataclass
class Event:
    id: int
    kind: str
    deps: set
    iteration: tuple
    line: int
    work: int = 0
    tensor: str = ""
    offsets: object = None
    width: int = 0
    buffer: Buffer = None
    fn: str = ""
    # Physical work descriptors stay separate from logical operations.
    reduction_lanes: int = 0
    reduction_warps: int = 1
    local_read: int = 0
    local_write: int = 0
    k_fragments: int = 0

    @property
    def nbytes(self):
        return 0 if self.offsets is None else self.width*self.offsets.size

    @property
    def addresses(self):
        return self.buffer.base + self.width*self.offsets


def known(v):
    require(v.value is not None and not v.ptr, "missing index/control data")
    return v.value


def scalar(v):
    x = known(v)
    require(np.ndim(x)==0 and np.asarray(x).dtype.kind in "iub", "non-integer bound")
    return int(x)


def deps_of(args):
    return frozenset().union(*(a.deps for a in args))


def expression(n, args, pid):
    fn = n["fn"]
    deps = deps_of(args)
    ptr = args[0].ptr if args else ""
    x = [a.value for a in args]
    if fn == "literal":
        value = n["value"]
        if value == "-inf":
            value = -np.inf
        out = np.broadcast_to(value,n.get("shape",()))
    elif fn == "pid":
        out = pid[n["axis"]]
    elif fn == "range":
        require(0 < n["end"]-n["start"] <= 2**20, "invalid range")
        out = np.arange(n["start"],n["end"])
    elif fn in ("broadcast","expand"):
        if x[0] is None:
            return Value(None,deps,ptr,tuple(n["shape"]))
        out = (np.broadcast_to(x[0],n["shape"]) if fn == "broadcast"
               else np.expand_dims(x[0],axis=n["axis"]))
    elif fn == "addptr":
        require(ptr and not args[1].ptr, "invalid pointer arithmetic")
        out = np.add(x[0],known(args[1]))
    else:
        x = list(map(known,args))
        if fn in BINARY:
            out = BINARY[fn](*x)
        elif fn == "cast":
            out = x[0]
        elif fn == "cmp":
            out = CMP[n["pred"]](*x)
        elif fn == "div":
            require(np.all(np.asarray(x[1])>0) and np.all(np.asarray(x[0])>=0),
                    "only nonnegative signed division supported")
            out = np.floor_divide(*x)
        elif fn == "select":
            out = np.where(*x)
        else:
            raise Unsupported(fn)
    if n.get("dtype") == "i32" and not ptr and fn in ("add","mul","sub"):
        require(np.all((out >= -2**31) & (out < 2**31)), "i32 overflow")
    return Value(out,deps,ptr,np.shape(out))


class Bound:
    """Bindings identify allocations independently of tensor/view names."""
    def __init__(self, doc, grid, bindings):
        validate(doc)
        require(len(grid)==3 and all(type(d) is int and d>0 for d in grid), "grid")
        require(list(grid)==doc["resources"].get("grid",list(grid)), "grid mismatch")
        self.doc, self.grid, self.bind = doc, grid, bindings
        self.initial = {}
        ranges = []
        used = set(a for n in walk(doc["body"]) for a in n["args"])
        for var, spec in doc["params"].items():
            if var not in used:
                continue
            require(var in bindings, "unbound "+var)
            v = bindings[var]
            if spec["pointer"]:
                require(isinstance(v,Buffer) and v.count>=spec.get("elements",1) and
                        v.base >= 0 and v.version >= 0 and v.placement in ("local","direct","staged"),
                        f"invalid allocation {var}")
                width = WIDTH[spec["dtype"]]
                require(v.base%width==0 and v.base+v.count*width<2**63, "address range")
                # This prototype does not model overlapping writes/atomics.
                # Require disjoint views instead of inventing an ordering.
                for lo,hi,other in ranges:
                    require(v.base+v.count*width<=lo or v.base>=hi, f"unresolved alias {var}/{other}")
                ranges.append((v.base,v.base+v.count*width,var))
                if v.data is not None:
                    require(len(v.data)==v.count and np.asarray(v.data).dtype.kind in "iu",
                            "index table size/type")
                self.initial[var] = Value(0,ptr=var)
                v = v.base
            else:
                require(isinstance(v,(float,int)) and
                        (not spec["dtype"].startswith("i") or type(v) is int), f"scalar {var}")
                self.initial[var] = Value(v)
            require("divisible" not in spec or v%spec["divisible"]==0, f"specialization {var}")

    def expand(self, pid, limit=16000):
        require(len(pid)==3 and all(0<=i<n for i,n in zip(pid,self.grid)), "CTA out of grid")
        return _Expansion(self,pid,limit).run()


class _Expansion:
    def __init__(self, bound, pid, limit):
        self.bound, self.pid, self.limit = bound,pid,limit
        self.events = []
        self.visits = 0
        self.staged_values = set()

    def event(self, n, wait, it, **kw):
        require(len(self.events)<self.limit, "local expansion limit")
        idx = len(self.events)
        self.events.append(Event(idx,n["kind"],set(wait),it,n.get("line",0),**kw))
        return frozenset([idx])

    def memory(self, n, args, wait, it):
        ptr = args[0]
        name = ptr.ptr
        require(name, "non-pointer access")
        buf = self.bound.bind[name]
        width = WIDTH[self.bound.doc["params"][name]["dtype"]]
        load = n["kind"] == "LOAD"
        require(load or buf.placement=="local", "write to read-only source")
        mask_id = 1 if load else 2
        addr = np.asarray(ptr.value, dtype=np.int64)
        if n.get("shape"):
            require(tuple(n["shape"]) == addr.shape, "access shape mismatch")
        if not load:
            require(args[1].shape == addr.shape, "store shape mismatch")
        mask = np.broadcast_to(known(args[mask_id]) if len(args)>mask_id else True,
                               addr.shape).astype(bool,copy=False)
        offsets = addr[mask].reshape(-1)
        if offsets.size:
            require(offsets.min()>=0 and offsets.max()<buf.count,
                    f"{name} outside allocation ({offsets.min()}..{offsets.max()} of {buf.count})")
            wait = self.event(n,wait,it,tensor=name,offsets=offsets,width=width,buffer=buf)
        data = None
        if load and buf.data is not None:
            data = np.empty(addr.shape, dtype=np.int64)
            if not mask.all():
                require(len(args)==3, "masked index without fallback")
                data[...] = known(args[2])
            data[mask] = np.asarray(buf.data)[offsets]
        return Value(data,frozenset(wait),shape=addr.shape)

    def compute(self, n, args, wait, it):
        dims = args[0].shape
        service = {}
        if n["kind"]=="MATMUL":
            m,k = dims
            r,j = args[1].shape
            require(r==k and args[2].shape==(m,j), "incompatible dot")
            work, dims = 2*m*j*k,(m,j)
            local = n.get("local_tile")
            if local and any(local["read"]):
                require(local["shapes"]==[[m,k],[k,j]],"ambiguous TTIR to TTGIR dot mapping")
                wm,wn=local["warps"]
                ld=st=0
                for v,enabled,replicas in zip(args[:2],local["read"],(wn,wm)):
                    if not enabled:
                        continue
                    size = 2*prod(v.shape)
                    ld += size*replicas
                    # cp.async already deposited the data. A value loaded
                    # outside the loop needs just one shared store per CTA.
                    if v.deps and v.deps not in self.staged_values:
                        if not v.deps.issubset(self.staged_ids):
                            st += size
                        self.staged_values.add(v.deps)
                service=dict(local_read=ld,local_write=st,k_fragments=(k+15)//16)
        elif n["kind"]=="REDUCE":
            axis = n["axis"]
            require(0<=axis<len(dims), "reduction axis")
            rest = dims[:axis]+dims[axis+1:]
            # MMA row fragments use four lanes per row on SM80.
            across=n.get("row_warps",self.bound.doc["resources"].get("num_warps",1) if len(dims)==1 else 1)
            lanes=min(dims[axis],4 if "row_warps" in n else 32)
            service=dict(reduction_lanes=lanes,reduction_warps=across)
            work,dims = (dims[axis]-1)*prod(rest),rest
        else:
            dims = np.broadcast_shapes(*(a.shape for a in args))
            work = prod(dims)
        require(tuple(n.get("shape",dims))==dims, f"shape mismatch at {n.get('line')}")
        return Value(None,self.event(n,wait,it,work=work,fn=n.get("fn",""),**service),shape=dims)

    def loop(self,n,args,env,ctrl,it):
        lo,hi,step = map(scalar,args[:3])
        require(step>0 and len(range(lo,hi,step))<=self.limit, "loop bound")
        state = args[3:]
        slots, staged = n.get("slots",1), n.get("staged",[])
        ring = {}
        for tick, i in enumerate(range(lo,hi,step)):
            frame = env.copy()
            frame[n["iv"]] = Value(i)
            frame.update(zip(n["state"],state))
            slot = tick%slots
            first = len(self.events)
            state = self.region(n["body"],frame,ctrl,it+(i,),staged,ring.get(slot,set()))
            # Hold only the inputs using this ring. Non-staged index reads can proceed.
            if staged:
                sources = {e.id for e in self.events[first:] if e.id in self.staged_ids}
                # A TTGIR wait may join K and V before QK, even if the textual
                # TTIR places V after QK. Resolve the edge after seeing both.
                require(len(sources)==len(staged), "partially masked async group")
                users = set()
                for event in self.events[first:]:
                    if event.deps & sources:
                        require(event.id not in sources, "non-independent async operands")
                        users.add(event.id)
                        event.deps.update(sources)
                ring[slot] = users or sources
            else:
                # No async evidence. Preserve an iteration boundary in local checks.
                ring[slot] = set(range(first,len(self.events)))
        return [Value(v.value,v.deps|ctrl,v.ptr,v.shape) for v in state]

    def region(self, body, env, ctrl, it, staged=(), previous=()):
        for n in body:
            self.visits += 1
            require(self.visits <= self.limit*128,"visit limit")
            tag = n["kind"]
            args = [env[a] for a in n["args"]]
            wait = deps_of(args) | ctrl
            if tag == "GUARD":
                if scalar(args[0]):
                    return []
                ctrl = wait
                continue
            if tag == "YIELD":
                return args
            if tag == "LOOP":
                result = self.loop(n,args,env,ctrl|deps_of(args[:3]),it)
            elif tag == "IF":
                key = "body" if scalar(args[0]) else "otherwise"
                # A taken branch inside a loop still reuses the outer
                # operand slots. Preserve the dependency on their last users.
                result = self.region(n.get(key,[]),env.copy(),wait,it,staged,previous)
                result = [Value(v.value,v.deps|wait,v.ptr,v.shape) for v in result]
            elif tag == "EXPR":
                result = [expression(n,args,self.pid)]
            elif tag in ("LOAD","STORE"):
                in_ring = tag=="LOAD" and n["out"][0] in staged
                if in_ring or not staged:
                    wait = wait.union(previous)
                before = len(self.events)
                v = self.memory(n,args,wait,it)
                if in_ring and before < len(self.events):
                    self.staged_ids.add(before)
                result = [v] if tag=="LOAD" else []
            else:
                result = [self.compute(n,args,wait,it)]
            require(len(n["out"])==len(result),"result arity")
            env.update(zip(n["out"],result))
        return []

    def run(self):
        self.staged_ids = set()
        self.region(self.bound.doc["body"],self.bound.initial.copy(),frozenset(),())
        return self.events


def replay(events, returns, service=lambda e:1):
    """One local DAG. returns(e,start) supplies (logical byte offset, length, ready tick)
    slices. This checker deliberately binds a whole LOAD to one consumer group.
    """
    pending = [len(e.deps) for e in events]
    after = [[] for _ in events]
    ready, times = [], {}
    for i,e in enumerate(events):
        require(i == e.id and all(0<=d<len(events) and d!=i for d in e.deps), "bad dependency")
        for d in e.deps:
            after[d].append(i)
        if not pending[i]:
            heapq.heappush(ready,(0,i))
    while ready:
        start,i = heapq.heappop(ready)
        e = events[i]
        if e.kind=="LOAD":
            end,offset = start,0
            for a,size,t in sorted(returns(e,start)):
                require(a==offset and size>0 and t>=start, "invalid or overlapping return")
                offset += size
                end = max(end,t)
            require(offset == e.nbytes, "incomplete delivery")
        else:
            end = start + service(e)
            require(end>=start,"negative service")
        times[i] = (start,end)
        for j in after[i]:
            pending[j] -= 1
            if not pending[j]:
                heapq.heappush(ready,(max(times[d][1] for d in events[j].deps),j))
    require(len(times)==len(events),"stalled replay")
    return times
