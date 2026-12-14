"""Drive a persistent replay process. Each batch has a clock and traffic acknowledgement."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from .forward import Forward
from .ir import require
from .hardware import add_hardware_args, from_args
from .runtime import sha
from .session import ReplayPolicy


PHYSICAL=("physical_hbm_read_B","physical_hbm_write_B")
WRITE_TOTALS=("hbf_write_B","hbf_write_submitted","kv_valid_B","kv_clean_B","kv_remote_load_B",
              "kv_save_fs","writeback_hbm_read_B","tx_write_B","tx_read_B",
              *PHYSICAL)


MANAGED_TOTALS=("kv_overlap_fs","kv_tail_fs","kv_hbm_released_B","sdk_mixed_admissions","kv_source_waits")
MANAGED_LAST=("hbf_peak_B","kv_reused_pages","peak_sdk_transactions")


def write_summary(result,metrics):
    """Copy only the device write fields. Scheduler metrics also contain request counts."""
    require(result.get("kv_writeback")==metrics.get("kv_writeback"),"inconsistent writeback mode")
    if "kv_writeback" not in result and not any(k in result for k in PHYSICAL):
        return {}  # 旧版只读回执没有物理流量合计。
    keys=PHYSICAL if "kv_writeback" not in result else ("kv_writeback","peak_tx_B","hbf_used_B",*WRITE_TOTALS)
    if "hbf_peak_B" in result:
        keys+=(*MANAGED_TOTALS,*MANAGED_LAST,"hbf_reclaimed_B","kv_async","kv_offload")
    require(all(result[k]==metrics[k] for k in keys),"inconsistent writeback totals")
    return {k:result[k] for k in keys}


class DeviceSession:
    worker_options = ()

    def __init__(self,model,path,worker,*,logged=0,arena_bytes=None,audit_writes=False,dirty_ways=0):
        require(not model.claimed and model.next_step==0 and not model.failed,
                "a request cannot be attached to a second device")
        require(not audit_writes or (worker and model.session.policy.store_policy=="writeback"),
                "write ledger requires execution with writeback")
        require(type(dirty_ways) is int and 0<=dirty_ways<16 and
                (not dirty_ways or (worker and model.session.policy.store_policy=="writeback")),
                "dirty ways require a writeback worker and a limit in [0,15]")
        self.dirty_ways=dirty_ways
        self.audit_writes=audit_writes
        self.model=model
        self.path=Path(path)
        s=model.session
        require(self.write_mode=="off" or (worker and s.budget),"KV writeback needs a live worker")
        if s.budget:
            require(arena_bytes is None, "set hbm.capacity_B in the hardware profile")
            arena_bytes=s.budget.limit
        self.end=80<<30 if arena_bytes is None else arena_bytes
        require(type(logged) is int and logged>=0 and self.end>s.arena,"invalid session limits")
        self.worker=Path(worker).resolve(strict=True) if worker else None
        self.path.mkdir(parents=True,exist_ok=False)
        model.claimed=True
        with (self.path/"plan.txt").open("x") as f:
            s.header(f,self.end,1,1,logged)
        self.policy=s.policy
        self.config=dict(tokens=model.tokens,layers=model.layers,max_decode=model.limit,prefix=model.prefix,
                         placement=model.placement,capacity_B=s.capacity,arena_limit_B=self.end,
                         hardware=s.hw,gpu=asdict(s.gpu),service=s.service,logged=logged,
                         schema=s.schema,**asdict(self.policy),
                         worker_sha256=sha(self.worker) if self.worker else None)
        if s.budget:
            self.config["memory"]=s.budget.fixed
            self.config.pop("capacity_B")
        if audit_writes:
            self.config["audit_writes"]=True
        if dirty_ways:
            self.config["dirty_ways"]=dirty_ways
        self.write("config",self.config)
        self.proc=None
        self.log=None
        self.count=self.clock=self.finish=self.resident=self.wait_ns=0
        self.dirty=0
        self.records=[]
        self.live_kv=set()
        self.hbf_live=s.remote
        self.reclaimed=0
        self.files={}
        self.closed=False
        self.open=False
        self.started=time.monotonic_ns()

    def write(self,key,data):
        (self.path/(key+".json")).write_text(json.dumps(data,indent=2)+"\n")

    def __enter__(self):
        require(not self.closed and not self.open,"device already opened")
        self.open=True
        if self.worker:
            self.log=(self.path/"run.log").open("x")
            try:
                command=[self.worker,"--stream",*self.worker_options]
                if self.audit_writes:
                    command.append("--audit-writes")
                if self.dirty_ways:
                    command.extend(["--dirty-ways",str(self.dirty_ways)])
                self.proc=subprocess.Popen(command,cwd=self.path,stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE,stderr=self.log,text=True)
            except BaseException:
                self.log.close()
                raise
        return self

    def __exit__(self,exc_type,exc,tb):
        self.closed=True
        try:
            if self.proc:
                if exc_type is not None or self.model.failed:
                    if self.proc.poll() is None:
                        self.proc.terminate()
                    self.proc.wait()
                else:
                    if self.live_kv:
                        self.retire_slots(sorted(self.live_kv))
                    output,_=self.proc.communicate("0\n")
                    self.log.write(output)
                    require(self.proc.returncode==0,"worker failed to drain")
        finally:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait()
            for f,_ in self.files.values():
                f.close()
            if self.proc:
                self.proc.stdout.close()
                self.proc.stdin.close()
            if self.log:
                self.log.close()
        if exc_type is None and not self.model.failed:
            s=self.model.session
            self.write("allocations",{k:dict(id=i,width=w,external=x,**asdict(b))
                                       for k,(i,b,w,x) in s.objects.items()})
            if s.budget:
                self.write("memory",dict(**s.budget.fixed,steps=self.model.memory))
            self.write("result",dict(steps=self.records,operations=self.count,arena_B=s.budget.peak if s.budget else s.arena,
                       final_fs=self.clock if self.worker else None,**self.write_metrics,
                       wall_s=(time.monotonic_ns()-self.started)/1e9,worker_wait_s=self.wait_ns/1e9))

    @property
    def write_mode(self):
        return self.model.session.hw["hybrid"]["kv_writeback"]

    def admit_slots(self,slots):
        if not self.model.session.budget.managed:
            return ""
        require(self.live_kv.isdisjoint(slots),"cannot reuse live KV slots")
        return "B "+str(len(slots))+" "+" ".join(map(str,slots))+"\n"

    def retire_slots(self,slots):
        require(slots and len(set(slots))==len(slots) and self.live_kv.issuperset(slots),
                "KV release outside live slots")
        self.proc.stdin.write("R "+str(len(slots))+" "+" ".join(map(str,slots))+"\n")
        self.proc.stdin.flush()
        while True:
            line=self.proc.stdout.readline()
            require(line,"worker stopped before KV release, see run.log")
            self.log.write(line)
            if line.startswith("v5-released "):
                _,freed,live,resident=line.split()
                break
        self.log.flush()
        self.live_kv.difference_update(slots)
        self.resident=int(resident)
        self.reclaimed+=int(freed)
        require(self.hbf_live-int(freed)==int(live)>=self.model.session.remote and
                (self.live_kv or int(live)==self.model.session.remote),"HBF release mismatch")
        self.hbf_live=int(live)

    def checkpoint(self,slots):
        if self.write_mode=="off":
            return ""
        require(slots and len(set(slots))==len(slots), "inconsistent KV batch slots")
        return "K "+str(len(slots))+" "+" ".join(map(str,slots))+"\n"

    def write_receipt(self,record,slots):
        if "hbm_read_B" in record:
            record["physical_hbm_read_B"]=record["hbm_read_B"]+record["replica_read_B"]
            record["physical_hbm_write_B"]=record["hbm_write_B"]+record["replica_write_B"]
        if self.write_mode=="off":
            return
        for k in ("hbf_write_submitted","hbf_write_B","kv_valid_B","kv_remote_load_B","kv_clean_B",
                  "kv_save_fs","writeback_hbm_read_B","tx_write_B","tx_read_B"):
            record[k]=sum(row[k] for row in self.rows)
        record["peak_tx_B"]=self.rows[-1]["peak_tx_B"]
        record["physical_hbm_read_B"]+=record["writeback_hbm_read_B"]
        budget=self.model.session.budget
        if budget.managed:
            for key in MANAGED_TOTALS:
                record[key]=sum(row[key] for row in self.rows)
            for key in (*MANAGED_LAST,"hbf_live_B"):
                record[key]=self.rows[-1][key]
            require(record["kv_overlap_fs"]+record["kv_tail_fs"]==record["kv_save_fs"] and
                    record["hbf_live_B"]==self.hbf_live+record["hbf_write_B"] and
                    record["kv_hbm_released_B"]==(record["hbf_write_B"] if budget.offload else 0),
                    "KV lifetime accounting mismatch")
            self.hbf_live=record["hbf_live_B"]
            self.live_kv.update(slots)
        pages=len({slot//2 for slot in slots})*2*self.model.layers
        require(record["hbf_write_submitted"]==pages and
                record["hbf_write_B"]==pages*4096==record["writeback_hbm_read_B"]==
                record["tx_write_B"]==record["tx_read_B"] and
                record["kv_valid_B"]==len(slots)*4096*self.model.layers and
                0<record["peak_tx_B"]<=self.model.session.hw["hybrid"]["tx_capacity_B"] and
                0<record["kv_save_fs"]<=record["end_fs"]-record["start_fs"] and
                (budget.managed or record["kv_save_fs"]==self.rows[-1]["kv_save_fs"]) and
                (self.write_mode!="save" or not record["kv_remote_load_B"]),
                "KV writeback acknowledgement mismatch")

    @property
    def write_metrics(self):
        if self.write_mode=="off":
            return {k:sum(r[k] for r in self.records) for k in PHYSICAL} if self.worker else {}
        totals={k:sum(r[k] for r in self.records) for k in WRITE_TOTALS}
        used=self.model.session.remote+totals["hbf_write_B"]
        if self.model.session.budget.managed:
            used=self.hbf_live
            b=self.model.session.hw["hybrid"]
            totals.update(kv_async=b["kv_async"],kv_offload=b["kv_offload"],hbf_reclaimed_B=self.reclaimed)
            totals.update({k:sum(r[k] for r in self.records) for k in MANAGED_TOTALS})
            totals.update({k:self.records[-1][k] if self.records else 0 for k in MANAGED_LAST})
        return dict(kv_writeback=self.write_mode,**totals,
                    peak_tx_B=max((r["peak_tx_B"] for r in self.records),default=0),
                    hbf_used_B=used)

    def _next(self,name):
        if name not in self.files:
            file=(self.path/name).open(newline="")
            self.files[name]=(file,csv.DictReader(file))
        return next(self.files[name][1])

    def _send(self,s,segment):
        require(s.arena<=self.end,"reserved address range exhausted")
        n=len(s.launches)
        block=str(n)+"\n"+"".join(b for _,b in s.launches)
        if segment=="input":
            block=self.admit_slots(self.model.current_slots)+block
        if segment=="output":
            block=self.checkpoint(self.model.current_slots)+block
        self.plan_hash.update(block.encode())
        self.batch.append(dict(segment=segment,count=n,sha256=sha256(block.encode()).hexdigest()))
        self.meta.extend(m for m,_ in s.launches)
        if not self.worker:
            self.count+=n
            return
        start=time.monotonic_ns()
        self.proc.stdin.write(block)
        self.proc.stdin.flush()
        while True:
            line=self.proc.stdout.readline()
            require(line,"worker stopped before completion, see run.log")
            self.log.write(line)
            if line.startswith("v5-complete "):
                _,end,when=line.split()
                break
        self.log.flush()
        self.wait_ns+=time.monotonic_ns()-start
        for m,_ in s.launches:
            row={k:int(v) for k,v in self._next("summary.csv").items()}
            t=self._next("timeline.csv")
            require(self.count==row["pass"]==int(t["pass"]) and m["kernel"]==t["kernel"] and
                    self.clock==int(t["start_fs"]) and self.resident==int(t["initial_resident_B"]) and
                    self.clock+row["elapsed_fs"]==int(t["finish_fs"])<=int(t["drained_fs"])==
                    self.clock+row["drained_fs"],"discontinuous execution")
            require(all(row[k]==v for k,v in m["expected"].items()),"IR accounting mismatch")
            self.dirty=self.policy.audit(row,self.dirty)
            if self.dirty_ways:
                require(0<=row["l2_early_writeback_B"]<=row["l2_writeback_B"],
                        "early writeback accounting mismatch")
            self.finish=int(t["finish_fs"])
            self.clock=int(t["drained_fs"])
            self.resident=row["l2_resident_B"]
            self.count+=1
            self.rows.append(row)
        require(self.clock==int(when) and self.count==int(end),"worker boundary mismatch")

    def forward(self,ids,*,kv_slots=None):
        require(self.open and not self.closed and (not self.worker or self.proc),"session is not open")
        start=time.monotonic_ns()
        at,wait,offset=self.clock,self.wait_ns,self.count
        step=self.model.next_step
        self.rows,self.meta,self.batch=[],[],[]
        self.plan_hash=sha256()
        self.model.step(ids,self._send,kv_slots=kv_slots)
        record=dict(step=step,phase="decode" if step else "prefill",context=self.model.tokens+
                    self.model.prefix+step,first=offset,operations=self.count-offset,
                    kernels=sum(x["kind"]=="KERNEL" for x in self.meta),plan_sha256=self.plan_hash.hexdigest())
        if self.worker:
            record.update(start_fs=at,finish_fs=self.finish,drained_fs=self.clock,end_fs=self.clock,
                     device_us=(self.clock-at)/1e9,forward_us=(self.finish-at)/1e9,
                     kernel_us=sum(r["elapsed_fs"] for m,r in zip(self.meta,self.rows,strict=True)
                                   if m["kind"]=="KERNEL")/1e9,
                     worker_wait_s=(self.wait_ns-wait)/1e9,
                     l2_dirty_B=self.dirty,
                     **{key:sum(r[key] for r in self.rows) for key in
                        ("events","read_B","write_B","hbm_read_B","hbm_write_B","hbf_read_B",
                         "l2_writeback_B","l2_new_dirty_B",
                         "hbf_submitted","lhb_read_B","replica_read_B","replica_write_B")})
        if self.dirty_ways:
            record["l2_early_writeback_B"]=sum(row["l2_early_writeback_B"] for row in self.rows)
        self.write_receipt(record,self.model.current_slots)
        record["wall_s"]=(time.monotonic_ns()-start)/1e9
        self.write("step"+str(step),dict(**record,input_ids=self.model.ids,kv_slots=self.model.current_slots,
                                         batches=self.batch,launches=self.meta))
        self.records.append(record)
        return record


def read_placement(path):
    def unique(items):
        require(len(dict(items))==len(items),"duplicate object in placement")
        return dict(items)
    spec=json.loads(path.read_text(),object_pairs_hook=unique)
    require(isinstance(spec,dict),"expected an object-to-path mapping")
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for path in ("archive","compiler","plans","out"):
        p.add_argument("--"+path,type=Path,required=True)
    p.add_argument("--worker",type=Path)
    p.add_argument("--kernel-policy",choices=("serial","intra"),default="serial",
                   help="optional explicit K/V packing fork with join before attention")
    p.add_argument("--plan-only",action="store_true",help="bind and hash each batch without executing it")
    p.add_argument("--tokens",type=int,choices=(512,1024,2048),default=512)
    p.add_argument("--layers",type=int,default=36)
    p.add_argument("--decode-steps",type=int,default=1)
    p.add_argument("--decode-ids",type=int,nargs="+",
                   help="one input token ID per decode, defaults to the recorded request")
    p.add_argument("--prefix",type=int,default=0,help="read-only cached tokens before the prompt")
    p.add_argument("--kv-slots",type=Path,help="JSON array of live KV slots in prompt and decode order")
    p.add_argument("--placement",type=Path,
                   help='JSON mapping such as {"L0.oproj":"direct","L1.kv":"staged"} (zero-based)')
    add_hardware_args(p)
    p.add_argument("--logged",type=int,default=0)
    p.add_argument("--dirty-ways",type=int,choices=range(16),default=0,
                   help="dirty lines per home set before early cleaning (0 disables it)")
    p.add_argument("--audit-writes",action="store_true",
                   help="attribute L2 dirty sectors and their later writebacks by allocation and launch")
    p.add_argument("--store-policy",choices=("writeback","through"),default=ReplayPolicy.store_policy)
    p.add_argument("--dot-rate",type=int,default=ReplayPolicy.dot_rate,help="shared dot FLOP per SM cycle, zero for peak")
    p.add_argument("--panel-cycles",type=int,default=ReplayPolicy.panel_cycles,help="dependent shared dot cycles per K16 panel")
    p.add_argument("--spills",choices=("off","all","scheduled"),default=ReplayPolicy.spills,
                   help="compiled local traffic: off, all to L2, or forward the immediate reload")
    p.add_argument("--stack-layout",choices=("cta","sm"),default=ReplayPolicy.stack_layout,
                   help="spill backing per CTA or per SM for single-resident kernels")
    p.add_argument("--no-split-flags",action="store_true",help="omit Split-K semaphore traffic for comparison")
    a=p.parse_args()
    if not a.plan_only and not a.worker:
        p.error("specify a worker or --plan-only")
    ar=a.archive/f"t{a.tokens}"
    prompt=json.loads((ar/"config/prompt.json").read_text())["tokens"][:a.tokens]
    if a.decode_ids is not None:
        decode=a.decode_ids
    else:
        decode=json.loads((ar/"gpu/measure-attention/requests.jsonl").read_text().splitlines()[0])["output_ids"][:a.decode_steps]
    require(len(decode)==a.decode_steps,"supply one --decode-ids value per decode step")
    slots=json.loads(a.kv_slots.read_text()) if a.kv_slots else None
    if a.kv_slots:
        require(isinstance(slots,list) and len(slots)==a.tokens+a.decode_steps and
                all(type(k) is int and 0<=k<len(slots) for k in slots) and
                len(set(slots))==len(slots),"expected one distinct slot per input token")
    placement=read_placement(a.placement) if a.placement else {}
    model=Forward(a.archive,a.compiler,a.plans,a.tokens,a.layers,a.decode_steps,placement,a.prefix,profile=from_args(a))
    model.session.policy=ReplayPolicy(a.store_policy,a.dot_rate,a.panel_cycles,a.spills,not a.no_split_flags,a.stack_layout)
    if a.kernel_policy=="intra":
        from .concurrency import BatchDevice, Work
        require(not a.plan_only and not a.audit_writes, "parallel groups need execution and group-level accounting")
        replay=BatchDevice(model,a.out,a.worker,mode="intra",dirty_ways=a.dirty_ways,logged=a.logged)
    else:
        replay=DeviceSession(model,a.out,None if a.plan_only else a.worker,logged=a.logged,
                             audit_writes=a.audit_writes,dirty_ways=a.dirty_ways)
    with replay as device:
        offset=0
        for ids in [prompt]+[[t] for t in decode]:
            block=slots[offset:offset+len(ids)] if slots is not None else None
            if a.kernel_policy=="intra":
                job=Work("v5-single",0,model,ids,block)
                result=device.run_batch([job],device.clock)
                print({k:v for k,v in result.items() if k!="requests"},flush=True)
            else:
                print(device.forward(ids,kv_slots=block),flush=True)
            offset+=len(ids)


if __name__=="__main__":
    main()
