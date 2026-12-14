"""Bounded graph and fork/join execution of address-bound kernels on one device.

Each lane is one captured sequence. A group is a device fence, not a sum
of component times. Only explicitly independent branches may share a group.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import math
import time

from .ir import require
from .live import DeviceSession
from .runtime import align


@dataclass
class Work:
    rid: str
    lane: int
    model: object
    ids: list
    slots: list | None


def waves(lane, fork):
    """Preserve FIFO order except the explicitly forked K and V copies."""
    i = 0
    while i < len(lane):
        meta = lane[i][0]
        if fork and meta["role"] == "kv_pack_k":
            require(i+1 < len(lane) and lane[i+1][0]["role"] == "kv_pack_v" and
                    meta["layer"] == lane[i+1][0]["layer"], "missing independent V pack")
            yield lane[i:i+2]
            i += 2
        else:
            yield lane[i:i+1]
            i += 1


def groups(lanes, mode):
    """One ordered stream per request when inter-request overlap is enabled."""
    if mode=="dag":
        from .dependencies import schedule
        yield schedule(lanes)
        return
    require(mode in ("serial","intra","inter","both"), "invalid kernel policy")
    parallel = mode in ("inter","both")
    streams = [waves(lane, mode in ("intra","both")) for lane in lanes]
    if not parallel:
        for stream in streams:
            yield from stream
        return
    for level in zip_longest(*streams, fillvalue=()):
        ready = []
        for branch in level:
            for item in branch:
                meta = item[0]
                # DMA and the shared KV object's scatter are fences. The worker
                # checks every remaining pair of input/output ranges as well.
                if meta["kind"] != "KERNEL" or meta["role"] == "kv_store":
                    if ready:
                        yield ready
                        ready = []
                    yield [item]
                else:
                    ready.append(item)
        if ready:
            yield ready


def packet(group, gpu):
    """Encode actual per-CTA costs with the same rounding as GPU.residency."""
    n = len(group)
    dag=bool(group and "dag_index" in group[0][0])
    require(1 <= n <= (256 if dag else 32), "unsupported concurrent kernel count")
    header = [f"0 {n}" if dag else str(n)]
    if n > 1 or dag:
        header.append(f"{gpu.blocks} {gpu.warps} {gpu.regs} {gpu.shared_B}")
        if dag:
            for i,(m,_) in enumerate(group):
                deps=m["depends_on"]
                require(m["dag_index"]==i and deps==sorted(set(deps)) and
                        all(0<=j<i for j in deps),"invalid kernel graph order")
                header.append(" ".join(map(str,[m["submit_offset_fs"],len(deps),*deps])))
        for m,_ in group:
            r = m["resources"]
            require(m["slots"] == gpu.residency(r) and (dag or m["kind"] == "KERNEL"),
                    "invalid grouped launch")
            warps = math.prod(r["block"])//32
            header.append(f"{warps} {warps*align(32*r['registers'],256)} {align(r['smem'],128)}")
    return "\n".join(header)+"\n"+"".join(text for _,text in group)


class BatchDevice(DeviceSession):
    worker_options = ("--parallel",)

    def __init__(self, model, path, worker, *, mode, dirty_ways, logged=0, batch_ir=None, compiler=None, kernel_streams=None):
        require(worker and mode in ("serial","intra","inter","both","dag"), "invalid batch worker")
        super().__init__(model,path,worker,dirty_ways=dirty_ways,logged=logged)
        self.mode = mode
        self.kernel_streams=kernel_streams
        if kernel_streams is not None:
            from .dependencies import validate_streams
            require(mode=="dag","stream plan requires DAG scheduling")
            self.config.update(kernel_streams=validate_streams(kernel_streams))
        self.config.update(kernel_policy=mode, batch_lowering="per-request",
                           kv_capacity=model.kv_capacity)
        self.batch_ir=batch_ir
        self.compiler=compiler
        if batch_ir:
            from pathlib import Path
            from .runtime import sha
            require(compiler is not None,"batch replay requires a compiler bundle")
            from .import_batch import width_label
            import json
            manifest=Path(batch_ir)/"batch.json"
            self.config.update(batch_lowering=width_label(json.loads(manifest.read_text())["requests"]),
                               batch_sha256=sha(manifest))
        self.write("config",self.config)
        self.group_index = 0

    def _submit_graph(self, streams, checkpoint=""):
        from .dependencies import assign_streams, schedule
        if self.kernel_streams is not None:
            assign_streams(streams,self.kernel_streams)
        self._submit([schedule(streams)],checkpoint)

    def _submit(self, plans, checkpoint=""):
        block = "".join(packet(g,self.model.session.gpu) for g in plans)
        checkpoint=self.admission+checkpoint
        self.admission=""
        self.digest.update((checkpoint+block).encode())
        begin = time.monotonic_ns()
        self.proc.stdin.write(checkpoint+f"{len(plans)} {self.clock}\n"+block)
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            require(line, "worker stopped before group completion, see run.log")
            self.log.write(line)
            if line.startswith("v5-complete "):
                _,end,when = line.split()
                break
        self.log.flush()
        self.wait_ns += time.monotonic_ns()-begin
        for plan in plans:
            self._consume(plan)
        require(int(end)==self.group_index and int(when)==self.clock, "group clock mismatch")

    def _consume(self, plan):
        row = {k:int(v) for k,v in self._next("summary.csv").items()}
        t = self._next("timeline.csv")
        c = self._next("capacity.csv")
        h = self.model.hardware["hybrid"]
        require(self.group_index == row["pass"] == int(t["pass"]) == int(c["pass"]) and
                int(t["start_fs"]) == self.clock and self.resident==int(t["initial_resident_B"]) and
                self.clock+row["elapsed_fs"] == int(t["finish_fs"]) <= int(t["drained_fs"]) ==
                self.clock+row["drained_fs"], "noncausal group")
        require(row["read_B"] == row["hit_B"]+row["merged_B"]+row["miss_B"]+row["sm_joined_B"]
                == row["gpu_return_B"]+row["sm_joined_B"] and
                row["miss_B"] == row["hbm_read_B"]+row["lhb_read_B"]+row["replica_read_B"] and
                row["hbf_read_B"] == 4096*row["hbf_submitted"] ==
                row["lhb_write_B"]+row["replica_write_B"] and
                int(c["rx_read_B"])==int(c["rx_write_B"])==row["replica_write_B"] and
                int(c["peak_device_reads"])<=h["device_credits"] and
                int(c["peak_rx_B"])<=h["rx_capacity_B"] and
                int(c["peak_lhb_B"])<=h["lhb_capacity_B"] and
                int(c["peak_replica_B"])<=h["replica_capacity_B"], "shared memory accounting mismatch")
        self.dirty=self.policy.audit(row,self.dirty)
        self.resident=row["l2_resident_B"]
        ends=[]
        for m,_ in plan:
            k = self._next("kernels.csv")
            ready=self.clock
            if "dag_index" in m:
                ready=max([self.clock+m["submit_offset_fs"]]+
                          [plan[j][0]["finish_fs"] for j in m["depends_on"]])
                m["ready_fs"]=ready
            require(int(k["pass"])==self.count and int(k["group"])==self.group_index and
                    k["kernel"]==m["kernel"] and ready==int(k["start_fs"])<=int(k["first_cta_fs"])
                    <=int(k["finish_fs"])<=int(k["group_drained_fs"])==int(t["drained_fs"]) and
                    all(int(k[key])==v for key,v in m["expected"].items()), "kernel work or timing mismatch")
            m.update(group=self.group_index, index=self.count, first_cta_fs=int(k["first_cta_fs"]),
                     finish_fs=int(k["finish_fs"]))
            self.count+=1
            self.meta.append(m)
            ends.append(m["finish_fs"])
        require(max(ends)==int(t["finish_fs"]) and all(
            sum(m["expected"][key] for m,_ in plan)==row[key] for key in plan[0][0]["expected"]),
            "group did not retire all kernels")
        self.group_index+=1
        self.clock=int(t["drained_fs"])
        self.rows.append(row)

    def run_batch(self, jobs, start_fs):
        require(self.open and not self.closed and jobs and start_fs>=self.clock and
                len({j.rid for j in jobs})==len(jobs)==len({j.lane for j in jobs}) and
                all(j.model.session is self.model.session for j in jobs), "invalid device batch")
        try:
            return self._run(jobs,start_fs)
        except BaseException:
            self.model.failed=True
            raise

    def _run(self, jobs, start_fs):
        # 一个调度批共用一次临时区预留，各请求占用不同区间，整批排空后统一释放。
        started=time.monotonic_ns()
        idx=len(self.records)
        s=self.model.session
        first_group,first_op=self.group_index,self.count
        self.rows,self.meta,self.digest=[],[],sha256()
        idle=start_fs-self.clock
        self.clock=start_fs
        requests=[dict(rid=j.rid, lane=j.lane, step=j.model.next_step, tokens=j.ids,
                       kv_slots=(j.slots if j.slots is not None else
                                 list(range(len(j.model.live_slots),len(j.model.live_slots)+len(j.ids)))),
                       context=j.model.prefix+len(j.model.live_slots)+len(j.ids))
                  for j in jobs]
        new_slots=[slot for r in requests for slot in r["kv_slots"]]
        s.budget.begin(s,idx,new_slots)
        self.admission=self.admit_slots(new_slots)
        # One compiled grid consumes both sequences. Never duplicate the weights
        # or launch the same grid again for the second request.
        layout=None
        streams_for_step=jobs
        chunk=getattr(self.model,"chunk_size",0)
        if (self.batch_ir and len(jobs)>1) or (chunk and len(jobs)==1 and jobs[0].model.next_step==0):
            from .fused import BatchLayout
            layout=BatchLayout.bind(jobs,allow_mixed=getattr(self.model,"mixed_chunk",False))
            from .import_batch import select_bundle
            if getattr(self.model,"adaptive",False):
                from .import_batch import bundle_for_width
                root=bundle_for_width(self.batch_ir,layout.size) if layout.size>1 else None
                require(sum(layout.queries)<=2048,"forward exceeds the IR row budget")
            else:
                root=select_bundle(self.batch_ir,layout.size,max(layout.lengths),
                                   prompts=None if layout.step else layout.lengths)
            f=layout.forward(jobs,root,self.compiler)
            streams_for_step=[Work("batch",0,f,[i for j in jobs for i in j.ids],
                                   [k for j in jobs for k in j.slots])]
        if layout:
            for info,context in zip(requests,layout.contexts,strict=True):
                info["context"]=context
        streams=[j.model.segments(j.ids,kv_slots=j.slots) for j in streams_for_step]
        checkpoint=self.checkpoint(new_slots)
        pending=[[] for _ in streams]
        count=payload=0
        for expected in ("input",*range(self.model.layers),"output"):
            lanes=[]
            for j,it in zip(streams_for_step,streams,strict=True):
                # 新成员的首个 Decode 可能与此前单跑或合批的步号重复。
                # 临时张量按调度轮次命名，持久 KV 与权重仍由同一会话持有。
                s.scope=f"batch{idx}." if layout else f"r{j.lane}."
                require(next(it)==expected, "incompatible segments")
                for m,_ in s.launches:
                    if layout:
                        m.update(members=[item.rid for item in jobs])
                    else:
                        m.update(rid=j.rid,lane=j.lane)
                lanes.append(s.launches[:])
                s.launches.clear()
            if self.mode!="dag":
                plans=list(groups(lanes,self.mode))
                if expected=="output" and checkpoint:
                    self._submit(plans,checkpoint)
                else:
                    self._submit(plans)
                continue
            # 限制同时持有的已展开 IR，在窗口内跨算子、跨层推进。
            size=sum(len(body) for lane in lanes for _,body in lane)
            width=sum(map(len,lanes))
            if count and (count+width>256 or payload+size>64<<20):
                self._submit_graph(pending)
                pending=[[] for _ in streams]
                count=payload=0
            for buf,lane in zip(pending,lanes,strict=True):
                buf.extend(lane)
            count+=width
            payload+=size
        if count:
            self._submit_graph(pending,checkpoint)
        for it in streams:
            require(next(it,None) is None,"trailing IR")
        s.scope=""
        self.model.memory.append(s.budget.finish(s))
        rec=dict(step=idx, requests=requests, first=first_op, operations=self.count-first_op,
                 groups=self.group_index-first_group, first_group=first_group, start_fs=start_fs,
                 end_fs=self.clock, idle_fs=idle, duration_fs=self.clock-start_fs,
                 plan_sha256=self.digest.hexdigest(), l2_dirty_B=self.dirty,
                 wall_s=(time.monotonic_ns()-started)/1e9)
        for key in ("events","read_B","write_B","hbm_read_B","hbm_write_B","hbf_read_B",
                    "l2_writeback_B","l2_new_dirty_B","hbf_submitted","lhb_read_B",
                    "replica_read_B","replica_write_B"):
            rec[key]=sum(x[key] for x in self.rows)
        self.write_receipt(rec,new_slots)
        if self.batch_ir:
            from .import_batch import width_label
            rec["lowering"]=width_label(len(jobs))
        if len(streams_for_step)==1:
            derived=getattr(streams_for_step[0].model,"derived",None)
            if derived and not min(r["step"] for r in requests):
                rec["derived_prefill"]=derived
        if layout:
            rec["batch_binding"]=layout.metadata()
            layout.publish(jobs)
        self.write("step"+str(idx),dict(**rec,launches=self.meta))
        self.records.append(rec)
        return rec
