"""hisim batches with distinct request histories and one persistent device."""
import json
import math

from .concurrency import BatchDevice, Work
from .forward import Forward, VOCAB
from .hisim import SingleRequest, FS, NO_DEADLINE, check
from .session import ReplayPolicy


class BatchRequests(SingleRequest):
    def __init__(self, settings, out):
        super().__init__(settings,out)
        self.spec = {}
        self.active = {}
        self.history = {}
        self.done = set()
        self.owners = {}
        self.lanes = {}
        self.max_batch = 0
        self.forwards = 0
        self.admission=None
        if settings.get("admission"):
            from .admission import Admission
            self.admission=Admission(settings,self.out)
        for i,x in enumerate(settings["requests"]):
            rid=x["id"]
            check(type(rid) is str and rid and rid not in self.spec, "invalid request identity")
            m,d=x["tokens"],x["decode_steps"]
            check(type(m) is int and (m in (512,1024,2048) or ((settings.get("batch_ir") or settings.get("adaptive")) and 0<m<=(32768 if settings.get("chunk_size") else 2048))) and type(d) is int and
                  0<=d<=32768-m-self.prefix and len(x["input_ids"])==m and
                  all(type(t) is int and 0<=t<VOCAB for t in x["input_ids"]) and
                  math.isfinite(x["arrival_ms"]) and x["arrival_ms"]>=0,
                  "invalid request configuration")
            self.spec[rid]=x
            self.lanes[rid]=i
        check(self.spec and 1<=settings["max_running"]<=16 and
              settings["kv_capacity"]>=max(x["tokens"]+x["decode_steps"] for x in self.spec.values()),
              "invalid multi-request capacity")
        self.rope_capacity=max(x["tokens"]+x["decode_steps"]+self.prefix for x in self.spec.values())

    def allow(self, rid, pending, now):
        if not self.admission or rid in self.active:
            return True
        live=0
        if self.device and self.admission.plan["writing"]:
            live=self.device.write_metrics["hbf_used_B"]-self.admission.plan["hbf_static_B"]
        return self.admission.allow(rid,pending,self.history,live,max(self.end,round(now*FS)))

    def _admit(self, rid):
        s=self.settings
        cfg=self.spec[rid]
        base=self.device.model if self.device else None
        model=Forward(s["archive"],s["compiler"],s["plans"],cfg["tokens"],self.layers,
                      cfg["decode_steps"],s["placement"],prefix=self.prefix,profile=s["hardware"],
                      shared=base,adaptive=s.get("adaptive",False),
                      decode_only=bool(s.get("chunk_size")) or (not s.get("adaptive") and cfg["tokens"] not in (512,1024,2048)),
                      kv_capacity=s["kv_capacity"],rope_capacity=self.rope_capacity)
        model.mixed_chunk=s.get("mixed_chunk",False)
        model.chunk_size=s.get("chunk_size",0)
        if not self.device:
            if self.admission:
                model.session.budget.set_admission(self.admission.plan)
            model.session.policy=ReplayPolicy(stack_layout=s["stack_layout"])
            self.device=self.stack.enter_context(BatchDevice(model,self.out/"device",s["worker"],
                mode=s["kernel_policy"],dirty_ways=s["dirty_ways"],batch_ir=s.get("batch_ir"),
                compiler=s["compiler"],kernel_streams=s.get("kernel_streams")))
        self.active[rid]=model
        self.history[rid]=[]

    def verify_history(self, batch):
        for req in batch.reqs:
            rid=req.rid
            # 只保留预装的只读前缀，避免调度器把新生成的在线 KV 变为共享前缀。
            if self.prefix:
                req.skip_radix_cache_insert=True
            check(rid in self.spec and rid not in self.done, "unknown or retired request")
            if self.prefix and rid not in self.active:
                check(list(req.get_fill_ids()[:self.prefix])==self.prefix_ids,"wrong shared prefix")
            expected=list(self.prefix_slots)+self.history.get(rid,[])
            if expected:
                mapping=batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx,:len(expected)]
                check(mapping.tolist()==expected,"scheduler changed live KV rows")

    def _jobs(self,batch,phase,now,request_ids,kv_slots,request_slices,token_ids):
        n=batch.batch_size
        check(not self.failed and not self.retired and n and
              n==len(request_ids)==len(set(request_ids))==len(request_slices)==len(token_ids)
              and len(self.prefix_slots)==self.prefix,"invalid scheduled batch")
        check(batch.request_info()==[[m,past+int(ph=="decode")] for ph,m,past in request_slices],
              "scheduler and token slices disagree")
        check(phase==("prefill" if any(t[0]=="prefill" for t in request_slices) else "decode"),
              "scheduler phase mismatch")
        logical=self.admission.plan["logical_slots"] if self.admission else self.settings["kv_capacity"]
        check(len(kv_slots)==len(set(kv_slots))==sum(t[1] for t in request_slices) and
              all(type(k) is int and self.prefix<k<=self.prefix+logical
                  and k not in self.owners for k in kv_slots), "duplicate, live or out-of-pool KV slot")
        if self.settings.get("batch_ir") and not self.settings.get("continuous"):
            check(n==len(self.spec)-len(self.done), "unexpected split of the captured batch")
        chunk=self.settings.get("chunk_size",0)
        if chunk and phase=="prefill":
            check(sum(t[1] for t in request_slices)<=chunk,"scheduler exceeded chunk budget")
        device_slots=[k-self.prefix-1 for k in kv_slots]
        if self.admission:
            device_slots=self.admission.bind(device_slots)
        jobs=[]
        offset=0
        for rid,(ph,m,past),ids in zip(request_ids,request_slices,token_ids,strict=True):
            check(rid in self.spec and rid not in self.done,"unknown or retired request")
            cfg=self.spec[rid]
            check(now+1>=round(cfg["arrival_ms"]*1e12), "request scheduled before arrival")
            if rid not in self.active:
                check(ph=="prefill" and past==self.prefix and len(self.active)<self.settings["max_running"],
                      "unexpected prefill, dynamic prefix, or concurrency limit")
                self._admit(rid)
            j=self.active[rid].next_step
            if not j:
                off=len(self.history[rid])
                check(ph=="prefill" and past==self.prefix+off and m>0 and len(ids)==m and
                      (chunk or m==cfg["tokens"]) and list(ids)==cfg["input_ids"][off:off+m],
                      "wrong chunk position, prompt or length")
            else:
                output=cfg.get("output_ids",self.settings.get("output_ids"))
                check(ph=="decode" and m==len(ids)==1 and 1<=j<=cfg["decode_steps"] and
                      ids[0]==(output[j-1] if output else 1) and
                      past==self.prefix+len(self.history[rid]), "decode dependency mismatch")
            slots=device_slots[offset:offset+m]
            offset+=m
            jobs.append(Work(rid,self.lanes[rid],self.active[rid],list(ids),
                             slots))
        return jobs

    def predict_step(self,batch,*,start_s,**kwargs):
        try:
            check(math.isfinite(start_s) and 0<=start_s<NO_DEADLINE/FS,"invalid scheduler time")
            tick=round(start_s*FS)
            check(tick<NO_DEADLINE,"scheduler clock overflow")
            eps=max(1,math.ceil(math.ulp(start_s)*FS))
            check(tick+eps>=self.end,"scheduler clock regressed")
            if abs(tick-self.end)<=eps:
                tick=self.end
            jobs=self._jobs(batch,now=tick,**kwargs)
            ordinals=[j.model.next_step for j in jobs]
            rec=self.device.run_batch(jobs,tick)
            check(rec["start_fs"]==tick and rec["end_fs"]>tick and
                  rec["hbf_read_B"]==4096*rec["hbf_submitted"],"device batch acknowledgement mismatch")
            if self.admission:
                self.admission.log("complete",rec["end_fs"],requests=[j.rid for j in jobs],
                    live_slots=len(self.admission.bound),hbf_live_B=rec.get("hbf_live_B"),
                    released_hbm_B=rec.get("kv_hbm_released_B",0))
            offset=0
            with (self.out/"bindings.jsonl").open("a") as stream:
                for j,step in zip(jobs,ordinals,strict=True):
                    raw=list(kwargs["kv_slots"][offset:offset+len(j.slots)])
                    offset+=len(j.slots)
                    entry=dict(batch=self.steps, request_id=j.rid, lane=j.lane, step=step,
                               phase="decode" if step else "prefill",emits_token=j.model.next_step>step,
                               past=self.prefix+len(self.history[j.rid]), input_ids=j.ids,
                               scheduler_slots=raw,device_slots=j.slots,start_fs=tick,end_fs=rec["end_fs"])
                    stream.write(json.dumps(entry)+"\n")
                    self.history[j.rid].extend(raw)
                    self.owners.update(dict.fromkeys(raw,j.rid))
            self.max_batch=max(self.max_batch,len(jobs))
            self.end=rec["end_fs"]
            self.pages+=rec["hbf_submitted"]
            self.steps+=1
            self.forwards+=len(jobs)
            return (self.end-tick)/FS
        except BaseException as error:
            self.abort(error)
            raise

    def retire(self, requests):
        try:
            for rid in requests:
                check(rid in self.active and not self.failed and
                      self.active[rid].next_step==self.spec[rid]["decode_steps"]+1,
                      "early, duplicate or unknown request retirement")
                model=self.active[rid]
                if not self.admission:
                    check(self.history[rid]==[k+self.prefix+1 for k in model.live_slots],
                          "inconsistent KV mapping on retirement")
                if self.settings.get("hardware",{}).get("hybrid",{}).get("kv_async") or \
                        self.settings.get("hardware",{}).get("hybrid",{}).get("kv_offload"):
                    self.device.retire_slots(model.live_slots)
                if self.admission:
                    self.admission.release([k-self.prefix-1 for k in self.history[rid]],model.live_slots)
                    self.admission.log("release",self.end,request=rid,live_slots=len(self.admission.bound),
                                       hbf_live_B=self.device.write_metrics.get("hbf_used_B"))
                model.release_kv()
                for k in self.history.pop(rid):
                    check(self.owners.pop(k)==rid,"KV ownership mismatch")
                del self.active[rid]
                self.done.add(rid)
                with (self.out/"retirements.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(rid=rid,end_fs=self.end,live_slots=len(self.owners)))+"\n")
            if len(self.done)==len(self.spec):
                check(not self.owners and not self.active, "live KV slots at shutdown")
                check(not self.admission or not self.admission.bound,"device KV rows not freed")
                self.stack.close()
                self.retired=True
        except BaseException as error:
            self.abort(error)
            raise
