"""Serial, address-bound kernel sequences on the single v5 worker.

The front end proves producer coverage with byte intervals. The worker runs
all CTAs through the same dynamic execution model and drains at a kernel
boundary. No latency or hit information is carried in a plan.
"""
from bisect import bisect_right
from dataclasses import asdict, dataclass, replace
from io import StringIO
from pathlib import Path
import csv
import heapq
import json
import math
import re
import subprocess
import time

import numpy as np

from .checker import Buffer, Event, WIDTH
from .compact import Rows, View
from .spill import PREFILL, PREFILL_PAIR, STACK, SpillFrames
from .ir import require, fingerprint
from .hardware import legacy_pool
from .runtime import (GPU, HARDWARE, PROFILE, align, bind_gemm, memory_profile, sha,
                      write_hardware, write_tiles)


def order_events(events):
    """A paired async wait may refer to a load later in TTIR text order."""
    ready = []
    followers = [[] for _ in events]
    left = []
    for i, e in enumerate(events):
        require(i == e.id and all(0 <= d < len(events) and d != i for d in e.deps),
                "invalid dependency")
        left.append(len(e.deps))
        for d in e.deps:
            followers[d].append(i)
        if not e.deps:
            heapq.heappush(ready, i)
    ordered = []
    while ready:
        i = heapq.heappop(ready)
        ordered.append(events[i])
        for j in followers[i]:
            left[j] -= 1
            if not left[j]:
                heapq.heappush(ready, j)
    require(len(ordered) == len(events), "cycle inside CTA")
    return ordered


def memory_rows(e):
    """Lower one masked tensor access, retaining address multiplicity.

    For a transposed dot operand the SSA traversal lists one column at a
    time. Recognize a full rectangular transpose and issue its contiguous
    rows in token order. This is a packetization assumption, not warp order.
    """
    if not e.tensor:
        return []
    a = np.asarray(e.offsets, dtype=np.int64).reshape(-1)
    require(len(a) and a.min() >= 0 and a.max() < e.buffer.count, "access outside view")
    if len(a) > 1 and a[1] != a[0]+1:
        second = np.flatnonzero(a == a[0]+1)
        if len(second) and len(a) % int(second[0]) == 0:
            m = a.reshape(-1, int(second[0]))
            if np.all(np.diff(m, axis=0) == 1):
                a = m.T.reshape(-1)
    cuts = np.flatnonzero(np.diff(a) != 1)+1
    bounds = np.concatenate(([0], cuts, [len(a)]))
    rows = []
    for i, j in zip(bounds, bounds[1:]):
        base, width = e.buffer.base+int(a[i])*e.width, int(j-i)*e.width
        if rows:
            start, size, n, stride = rows[-1]
            if width == size and base >= start+size and (n == 1 or base == start+n*stride):
                rows[-1] = (start, size, n+1, base-start if n == 1 else stride)
                continue
        rows.append((base,width,1,0))
    require(sum(w*n for _,w,n,_ in rows) == e.nbytes, "lost tensor bytes")
    return rows


def split_reads(ops, segments):
    """Resolve virtual KV loads into disjoint prefix/live ranges before issue.
    All original users wait for every nonempty fragment of their operand.
    """
    expanded,ids=[],{}
    for e in ops:
        first=len(expanded)
        if e.tensor not in segments:
            expanded.append(e)
        else:
            require(e.kind=="LOAD","segmented KV is read-only")
            lo=0
            for suffix,buf in zip(("_prefix","_live"),segments[e.tensor]):
                hi=lo+buf.count
                offsets=np.asarray(e.offsets)
                take=offsets[(offsets>=lo)&(offsets<hi)]-lo
                if take.size:
                    expanded.append(replace(e,tensor=e.tensor+suffix,buffer=buf,offsets=take))
                lo=hi
            require(sum(x.nbytes for x in expanded[first:])==e.nbytes,"lost KV bytes")
        ids[e.id]=range(first,len(expanded))
    return [replace(e,id=i,deps={k for d in e.deps for k in ids[d]}) for i,e in enumerate(expanded)]


def flag_events(events, depth, flags):
    """Fence all partial C stores before publishing a tile's flag.

    Represent only the successful acquire. Earlier polls are not observable
    from the bound IR. The next partition can still issue independent A/B.
    """
    word=View(Rows(((0,1,0),),4,4),0)
    out=[]
    mapped={}
    release=None
    for z in range(depth):
        stores=set()
        acquire=None
        for e in events:
            if e.iteration[0]!=z:
                continue
            deps={mapped[d] for d in e.deps}
            if e.tensor=="C" and e.kind=="LOAD":
                require(z>0 and release is not None,"missing previous Split-K writer")
                if acquire is None:
                    acquire=len(out)
                    out.append(Event(acquire,"LOAD",deps | {release},(z,),0,tensor="S",
                                     buffer=flags,offsets=word,width=1))
                deps.add(acquire)
            if e.kind=="STORE":
                require(e.tensor=="C","unknown tile output")
                stores.add(len(out))
            mapped[e.id]=len(out)
            out.append(replace(e,id=len(out),deps=deps))
        require(stores and (acquire is not None)==(z>0),"invalid Split-K partition")
        release=len(out)
        out.append(Event(release,"STORE",stores,(z,),0,tensor="S",buffer=flags,offsets=word,width=1))
    require(len(mapped)==len(events),"lost partition events")
    return out


def merge(spans):
    result = []
    for begin, end in sorted(spans):
        if result:
            require(begin >= result[-1][1], "overlapping producers")
            if begin == result[-1][1]:
                result[-1] = (result[-1][0],end)
                continue
        result.append((begin,end))
    return result


def symbol(text):
    require(re.fullmatch(r"[a-zA-Z0-9_./-]+",text) and text != "-", "invalid identifier")
    return text


SERVICE = PROFILE.with_name("service.json")
SERVICE_KEYS = ("direction_run_grants", "entry_ns", "immutable_merge_B", "sfu_per_cycle",
                "sfu_latency", "shuffle_latency", "barrier_fixed", "barrier_per_warp",
                "shared_B_per_cycle", "ldsm_latency")


@dataclass(frozen=True)
class ReplayPolicy:
    """Effective rates for IR dots with explicit shared staging, on SM80."""
    store_policy: str = "writeback"
    dot_rate: int = 832       # FLOP / SM cycle, 0 selects hardware peak
    panel_cycles: int = 192   # dependent CTA cycles per K16 panel, 0 disables

    spills: str = "scheduled"
    split_flags: bool = True
    stack_layout: str = "cta"

    def check(self, gpu):
        require(self.stack_layout in ("cta","sm"),"invalid stack layout")
        require(type(self.split_flags) is bool,"invalid Split-K flag policy")
        require(self.spills in ("off","all","scheduled"),"invalid spill policy")
        require(self.store_policy in ("writeback","through") and type(self.dot_rate) is int and
                0<=self.dot_rate<=gpu.tensor_flops and type(self.panel_cycles) is int and
                0<=self.panel_cycles<=65536,"invalid replay policy")

    def audit(self, row, dirty):
        wb = self.store_policy=="writeback"
        require(dirty+row["l2_new_dirty_B"]==row["l2_dirty_B"]+row["l2_writeback_B"]
                and row["hbm_write_B"]==(row["l2_writeback_B"] if wb else row["write_B"])
                and row["l2_dirty_B"]<=row["l2_resident_B"]
                and (wb or not (row["l2_new_dirty_B"] or row["l2_writeback_B"])),
                "write accounting mismatch")
        return row["l2_dirty_B"]


class Session:
    """Allocate each version once. Remote objects occupy the first pages."""
    def __init__(self, route="local", *, gpu=None, capacity=None, hardware=None, service=None, policy=ReplayPolicy()):
        require(route in ("local","direct","staged"),"unknown route")
        self.hw = hardware if hardware is not None else memory_profile()
        self.route = route
        self.gpu = GPU(**self.hw["gpu"]) if gpu is None else gpu
        self.capacity = legacy_pool(self.hw,route) if capacity is None else capacity
        policy.check(self.gpu)
        self.policy=policy
        self.service = dict(self.hw["service"] if service is None else service)
        require(set(self.service)==set(SERVICE_KEYS) and
                all(type(v) is int and 0<=v<2**32 for v in self.service.values()) and
                self.service["direction_run_grants"]<=self.hw["hbm"]["queue_entries_per_direction"] and
                self.service["immutable_merge_B"]<=4096 and self.service["sfu_per_cycle"] and
                self.service["shared_B_per_cycle"],"invalid service profile")
        self.arena = self.remote = self.direct_end = 0
        self.budget = None
        self.scope = ''
        self.objects, self.visible = {}, {}
        self.launches = []

    def allocate(self, name, count, width=2, *, external=False, source=False, data=None, route=None,
                 scratch=None):
        name=self.scope+name
        symbol(name)
        require(name not in self.objects and count>0 and width in (1,2,4,8),"invalid allocation")
        require(not source or external, "HBF source must be immutable")
        require(data is None or len(data)==count, "invalid control data")
        require(route is None or (source and route in ("local","direct","staged")), "invalid source route")
        base = self.arena
        placement = route or (self.route if source else "local")
        require(placement=="local" or self.remote==base, "allocate remote pages before local objects")
        if placement=="direct":
            require(self.route=="direct" and self.direct_end==base, "Direct range must precede Staged")
        elif placement=="staged":
            require(self.route=="staged" or (self.route=="direct" and self.direct_end),
                    "invalid Staged range")
        if self.budget:
            require(not source and placement=="local","only local scratch can be allocated after binding")
            require(scratch is None or (not external and data is None),"only produced tensors can reuse a slot")
            base=self.budget.reserve(self,name,align(count*width,4096),scratch)
        end = base+count*width
        self.arena = max(self.arena,align(end,4096))
        if placement!="local":
            self.remote = self.arena
        if placement=="direct":
            self.direct_end = self.remote
        b = Buffer(base,count,data,placement,0,name)
        self.objects[name] = (len(self.objects)+1,b,width,external)
        self.visible[name] = [(base,end)] if external else []
        return b

    def _view(self, buf, width):
        require(buf.allocation in self.visible,"unknown or retired tensor allocation")
        number, obj, w, external = self.objects[buf.allocation]
        require(w==width and buf.placement==obj.placement and buf.version==obj.version and
                buf.base>=obj.base and buf.base+width*buf.count<=obj.base+w*obj.count and
                buf.data is obj.data, "mismatched tensor range, version or binding")
        return number, external

    def _read(self, buf, start, end):
        require(buf.allocation in self.visible,"unknown or retired tensor allocation")
        intervals = self.visible[buf.allocation]
        i = bisect_right(intervals,(start,math.inf))-1
        require(i>=0 and intervals[i][1]>=end, f"{buf.allocation} read before publication")

    def _launch(self, name, form, views, resources, source, content, totals, writes):
        require(all(x[0]["kernel"]!=name for x in self.launches),"duplicate kernel name")
        slots = self.gpu.residency(resources)
        header = StringIO()
        print(symbol(name), form, slots, len(views), file=header)
        for t,(buf,width) in views.items():
            number,external = self._view(buf,width)
            print(symbol(t),buf.base,buf.count*width,number,int(not external),file=header)
        published = {k:merge(self.visible[k]+v) for k,v in writes.items()}
        self.visible.update(published)
        meta = dict(kernel=name, form=form, slots=slots, resources=resources, source=source,
                    views={t:[b.allocation,b.base,b.count*w,b.version] for t,(b,w) in views.items()},
                    expected=totals)
        self.launches.append((meta,header.getvalue()+content))

    def ir(self, name, bound, resources, *, segments=None, cubin=None):
        """Use the same SSA expansion as the independent byte-range checker."""
        views = {t:(bound.bind[t],WIDTH[bound.doc["params"][t]["dtype"]])
                 for t,v in bound.initial.items() if v.ptr}
        require(list(bound.grid)==resources["grid"], "specialized grid mismatch")
        if segments:
            for key,pair in segments.items():
                virtual,w=views.pop(key)
                require(len(pair)==2 and sum(v.count for v in pair)==virtual.count,"KV length mismatch")
                for suffix,buf in zip(("_prefix","_live"),pair):
                    views[key+suffix]=(buf,w)
        frames = None
        source = dict(origin=bound.doc["origin"], ir=fingerprint(bound.doc), artifact=bound.doc["source"])
        if cubin:
            source["cubin"] = cubin
            if self.policy.spills != "off" and (cubin,source["artifact"]["hashes"]["ttir"]) in (PREFILL,PREFILL_PAIR):
                require(STACK not in views, "reserved stack name")
                frames = SpillFrames(self, name, resources, cubin)
                views[STACK] = (frames.buffer, 4)
                source["stack"] = frames.info
        def ctas():
            nx, ny, nz = bound.grid
            for z in range(nz):
                for y in range(ny):
                    for x in range(nx):
                        ops=bound.expand((x,y,z))
                        if frames:
                            ops=frames.lower((z*ny+y)*nx+x,ops)
                        yield split_reads(ops,segments) if segments else ops
        self.events(name,views,resources,ctas(),source,frames=frames)

    def events(self, name, views, resources, ctas, source, *, inplace=(), frames=None):
        """One graph per CTA, preserving dependencies, tail masks and loop carries."""
        body = StringIO()
        totals = dict(read_B=0,write_B=0,flops=0,adds=0,events=0,ctas=0)
        writes = {}
        stores=set()
        # 按 IR 实际触及的 2 KiB KV 行建依赖，共用池中的其他槽位可并行。
        kv_rows={t:set() for t,(b,_) in views.items() if self.budget and
                 b.allocation in self.budget.online}
        updates = {views[key][0].allocation for key in inplace}
        warps = math.prod(resources["block"])//32
        for z, events in enumerate(ctas):
            ordered = order_events(events)
            require(ordered,"empty CTA")
            # An explicit in-place template must read exactly the bytes
            # it updates in this CTA, and order the store after those reads.
            reads,changed,ancestors={},{},{}
            local_writes=[]
            indices = {e.id:totals["events"]+j for j,e in enumerate(ordered)}
            for e in ordered:
                if updates or frames:
                    ancestors[e.id]=set(e.deps).union(*(ancestors[d] for d in e.deps))
                rows = memory_rows(e)
                require(e.kind in ("LOAD","STORE","MATMUL","ELEMENTWISE","REDUCE") and
                        bool(rows)==(e.kind in ("LOAD","STORE")) and
                        (e.work==0 if rows else e.work>0),"invalid IR service")
                if e.tensor:
                    buf,w = views[e.tensor]
                    require(e.buffer is buf and e.width==w,"unbound view in CTA")
                    _, external = self._view(buf,w)
                    store = e.kind=="STORE"
                    if store:
                        stores.add(e.tensor)
                    require(not store or not external, "write to immutable input")
                    totals["write_B" if store else "read_B"] += e.nbytes
                    for addr,width,count,stride in rows:
                        for j in range(count):
                            begin = addr+j*stride
                            if e.tensor in kv_rows:
                                kv_rows[e.tensor].update(range(begin//2048,(begin+width-1)//2048+1))
                            if frames and buf is frames.buffer:
                                # Private stack accesses never publish an output
                                # to another CTA or to the next kernel.
                                lo = buf.base + z*frames.info["frame_B"]
                                end = begin + width
                                require(lo<=begin<end<=lo+frames.info["frame_B"],"stack frame alias")
                                if store:
                                    local_writes.append((begin,end,e.id))
                                else:
                                    require(any(a<=begin and end<=b and i in ancestors[e.id]
                                                for a,b,i in local_writes),"stack reload before store")
                                continue
                            if buf.allocation in updates:
                                group=changed if store else reads
                                group.setdefault(buf.allocation,[]).append((begin,begin+width,e.id))
                            if store:
                                writes.setdefault(buf.allocation,[]).append((begin,begin+width))
                            else:
                                self._read(buf,begin,begin+width)
                else:
                    totals["flops" if e.kind=="MATMUL" else "adds"] += int(e.work)
                extra = () if rows else (int(e.fn in ("exp","log","div","rsqrt")),
                         e.reduction_lanes,e.reduction_warps,warps,e.local_read,e.local_write,e.k_fragments)
                print(z,e.kind,e.tensor or "-",e.buffer.version if e.tensor else 0,e.work,
                      len(e.deps),len(rows),*extra,*sorted(indices[d] for d in e.deps),file=body)
                for row in rows:
                    print(*row,file=body)
            for key in updates:
                before,after=reads.get(key,[]),changed.get(key,[])
                require(merge((a,b) for a,b,_ in before)==merge((a,b) for a,b,_ in after),
                        "in-place range mismatch")
                for lo,hi,store in after:
                    require(all(load in ancestors[store] for a,b,load in before if lo<b and a<hi),
                            "unordered in-place store")
            totals["events"] += len(events)
            totals["ctas"] += 1
        require(totals["ctas"]==math.prod(resources["grid"])>0,"incomplete CTA grid")
        content = f'1 {totals["ctas"]} {totals["events"]}\n0 0 0\n'+body.getvalue()
        if updates:
            for key in updates:
                require(key in writes,"missing in-place store")
                merge(writes.pop(key))  # Reject overlapping CTA outputs.
            source=dict(source,inplace=sorted(updates))
        form = "variable"
        if frames and self.policy.stack_layout=="sm":
            require(self.gpu.residency(resources)==1,"SM stack needs one resident CTA per SM")
            frames.info["backing_frames"]=min(totals["ctas"],self.gpu.sms)
            form = "variable_sm_stack"
        self._launch(name,form,views,resources,source,content,totals,writes)
        self.launches[-1][0]["store_views"]=sorted(stores)
        if kv_rows:
            self.launches[-1][0]["kv_ranges"]={
                t:merge((i*2048,(i+1)*2048) for i in ids) for t,ids in kv_rows.items()}

    def gemm(self,name,plan,a,b,c,*,flags=None,rows=None):
        """Retain the checked tile translations and the Split-K dependency chain."""
        views = dict(A=a,B=b,C=c)
        m,n,k = plan["shape"]
        if rows is not None:
            m=rows
        require((a.count,b.count,c.count)==(m*k,n*k,m*n),"invalid GEMM shape")
        for buf in (a,b):
            self._view(buf,2)
            self._read(buf,buf.base,buf.base+2*buf.count)
        require(not self._view(c,2)[1],"immutable GEMM output")
        resources=plan["kernel"]["resources"]
        depth=resources["grid"][2]
        if rows is None:
            graph,_,events,shifts=bind_gemm(plan,views)
            source=dict(origin="trace",plan=graph.digest)
        else:
            from .adaptive import bind_rows
            graph,_,events,shifts=bind_rows(plan,views,m)
            resources=dict(resources,grid=[graph.gx,len(shifts)//graph.gx,depth])
            source=dict(origin="derived",plan=graph.digest,rows=m,template_rows=plan["shape"][0],
                        tail_rows=m%graph.bm,issued_rows=resources["grid"][1]*graph.bm)
        if flags is not None and self.policy.split_flags:
            require(depth>1 and flags.count==4*len(shifts) and not self._view(flags,1)[1]
                    and flags.base%4==0 and graph.plan["kernel"]["source"]["producer"]=="Split-K trace",
                    "invalid Split-K initialization")
            self._read(flags,flags.base,flags.base+flags.count)
            views["S"]=flags
            # Trace identifies the flag by logical output coordinates,
            # including launches whose grid order is swizzled.
            shifts=[(*v,4*((v[0]//(2*graph.bm*k))*graph.gx + v[1]//(2*graph.bn*k))) for v in shifts]
            require(sorted(v[3] for v in shifts)==list(range(0,flags.count,4)),
                    "aliased Split-K semaphores")
            events=flag_events(events,depth,flags)
            source["semaphore"]=dict(tiles=len(shifts), publishes=depth*len(shifts),
                                      acquires=(depth-1)*len(shifts), wait="successful load only")
        content = StringIO()
        masked=rows is not None and m%graph.bm!=0
        if masked:
            print(m,graph.bm,graph.bn,file=content)
        write_tiles(content,events,shifts,depth)
        totals = dict(ctas=len(shifts)*depth,events=len(shifts)*len(events))
        for key,kind in (("read_B","LOAD"),("write_B","STORE"),("flops","MATMUL"),("adds","ELEMENTWISE")):
            totals[key] = len(shifts)*sum(e.nbytes or e.work for e in events if e.kind==kind)
        if masked:
            # 尾块仍执行完整矩阵指令，只有有效行可以读取 A、累加和写回 C。
            omitted=graph.bm-m%graph.bm
            totals["read_B"]-=2*omitted*(graph.gx*k+(depth-1)*n)
            totals["write_B"]-=2*omitted*n*depth
        if rows is not None:
            expected=2*(m*k*graph.gx+n*k*resources["grid"][1]+(depth-1)*m*n)
            if "semaphore" in source:
                expected+=4*source["semaphore"]["acquires"]
            require(totals["read_B"]==expected,"masked GEMM read mismatch")
        require(totals["write_B"]==2*m*n*depth+4*source.get("semaphore",{}).get("publishes",0),
                "incomplete Split-K stores")
        self._launch(name,"masked" if masked else "regular",{t:(buf,1 if t=="S" else 2) for t,buf in views.items()},resources,
                     source,content.getvalue(),totals,
                     {c.allocation:[(c.base,c.base+2*c.count)]})
        self.launches[-1][0]["store_views"]=["C","S"] if "S" in views else ["C"]

    def header(self, f, arena, slots, launches, logged):
        opt=self.policy
        opt.check(self.gpu)
        b=self.hw["hybrid"]
        require(b["kv_writeback"]=="off" or self.budget, "KV writeback requires a live request")
        print(self.schema,self.route,launches,logged,file=f)
        print(self.remote,arena,self.direct_end,*(self.service[k] for k in SERVICE_KEYS),
              int(opt.store_policy=="writeback"),opt.dot_rate,opt.panel_cycles,file=f)
        write_hardware(f,self.hw,self.gpu,slots,self.capacity,launches,logged)
        if self.budget:
            h = self.budget.fixed
            print(h["staged_reserved_B"],h["hbm_capacity_B"],h["sram_capacity_B"],file=f)
            if b["kv_writeback"]!="off":
                limit=b["hbf_capacity_B"]
                print(b["kv_writeback"],b["tx_capacity_B"],limit if limit is not None else 2**64-1,
                      self.budget.kv_slots,len(self.budget.kv_tensors),file=f)
                for allocation,base in self.budget.kv_tensors:
                    print(allocation,base,file=f)
                if self.budget.managed:
                    print(int(b["kv_async"]),int(b["kv_offload"]),file=f)

    def export(self,path,logged=0):
        require(self.launches and self.remote<self.arena and
                (self.route=="local")== (self.remote==0),"empty session or missing remote source")
        with path.open("x") as f:
            self.header(f,self.arena,self.launches[0][0]["slots"],len(self.launches),logged)
            for _,content in self.launches:
                f.write(content)

    @property
    def schema(self):
        if self.budget and self.hw["hybrid"]["kv_writeback"]!="off":
            return "v5-worker-9" if self.budget.managed else "v5-worker-8"
        return "v5-worker-7" if self.budget else "v5-worker-6"

    def prepare(self,out,*,worker=None,logged=0):
        """Materialize a checked plan without attributing any execution time."""
        require(type(logged) is int and logged>=0,"invalid event log limit")
        out = Path(out)
        out.mkdir(parents=True,exist_ok=False)
        plan = out/"plan.txt"
        self.export(plan,logged)
        meta = dict(schema=self.schema,service=self.service,route=self.route,**asdict(self.policy),worker_sha256=sha(worker) if worker else None,
                    hardware=self.hw,hardware_sha256=sha(HARDWARE),profile_sha256=sha(PROFILE),
                    gpu=asdict(self.gpu),capacity_B=self.capacity,logged=logged,input_sha256=sha(plan),
                    launches=[m for m,_ in self.launches],
                    allocations={k:dict(id=i,width=w,external=external,**asdict(b))
                                 for k,(i,b,w,external) in self.objects.items()})
        record = out/"run.json"
        record.write_text(json.dumps(meta,indent=2)+"\n")
        return meta

    def run(self,worker,out,*,logged=0):
        out = Path(out)
        worker = Path(worker).resolve(strict=True)
        meta = self.prepare(out,worker=worker,logged=logged)
        record = out/"run.json"
        start = time.monotonic()
        with (out/"run.log").open("w") as log:
            subprocess.run([worker],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
        meta["worker_seconds"] = time.monotonic()-start
        with (out/"summary.csv").open() as f:
            rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
        with (out/"timeline.csv").open() as f:
            clock = list(csv.DictReader(f))
        require(len(rows)==len(clock)==len(self.launches),"missing launch")
        at = resident = dirty = 0
        for i,(row,t,(m,_)) in enumerate(zip(rows,clock,self.launches)):
            require(i==row["pass"]==int(t["pass"]) and t["kernel"]==m["kernel"] and
                    int(t["start_fs"])==at and int(t["initial_resident_B"])==resident and
                    at+row["elapsed_fs"]==int(t["finish_fs"])<=int(t["drained_fs"])==at+row["drained_fs"],
                    "kernel time or cache discontinuity")
            require(all(row[k]==v for k,v in m["expected"].items()),"IR accounting mismatch")
            dirty=self.policy.audit(row,dirty)
            at, resident = int(t["drained_fs"]), row["l2_resident_B"]
        meta["device_drained_fs"] = at
        record.write_text(json.dumps(meta,indent=2)+"\n")
        return rows
