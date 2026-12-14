"""Bind one captured multi-sequence execution to the current scheduler batch."""
from dataclasses import dataclass
from pathlib import Path

from .forward import Forward
from .ir import require


@dataclass(frozen=True)
class BatchLayout:
    # Offsets into the concatenated hidden tensor and each private KV list.
    lengths: list
    steps: list
    positions: list
    qptr: list
    kvptr: list
    indices: list
    histories: list
    prefix: int

    @property
    def size(self):
        return len(self.lengths)

    @property
    def step(self):
        # Shared launch ordinal only. Per-request positions never use this value.
        return min(self.steps)

    @property
    def queries(self):
        return [hi-lo for lo,hi in zip(self.qptr,self.qptr[1:])]

    @property
    def contexts(self):
        return [self.prefix+n+i for n,i in zip(self.lengths,self.steps,strict=True)]

    @classmethod
    def bind(cls,jobs,*,allow_mixed=False):
        chunked=bool(jobs and getattr(jobs[0].model,"chunk_size",0))
        require((len(jobs)>1 or (chunked and len(jobs)==1 and jobs[0].model.next_step==0))
                and len({j.rid for j in jobs})==len(jobs), "expected distinct batch members")
        ref=jobs[0].model
        # 长提示的本轮终点由已发布的历史和本轮新增行决定。
        lengths=[j.model.tokens if j.model.next_step else len(j.model.live_slots)+len(j.ids) for j in jobs]
        steps=[j.model.next_step for j in jobs]
        extend=0 in steps
        require(all(i==0 for i in steps) or all(i>0 for i in steps) or
                (allow_mixed and steps[0]==0 and all(i>=0 for i in steps)
                 and steps==sorted(steps,key=bool)),
                "mixed Prefill/Decode needs a separate dispatch")
        require(all(j.model.limit>=i and j.model.session is ref.session and
                    not j.model.failed and j.model.prefix==ref.prefix and
                    j.slots is not None and len(j.ids)==len(j.slots)>0 and
                    (len(j.model.live_slots)==n+i-1 and len(j.ids)==1 if i else
                     (n<=j.model.tokens if chunked else n==j.model.tokens==len(j.ids)))
                    for j,n,i in zip(jobs,lengths,steps,strict=True)), "inconsistent sequence history")
        histories=[s for j in jobs for s in j.model.live_slots]
        pool=histories+[s for j in jobs for s in j.slots]
        require(len(pool)==len(set(pool)) and all(type(s) is int and 0<=s<ref.kv_capacity for s in pool),
                "invalid or shared online KV")
        indices,positions,qp,kp=[],[],[0],[0]
        for job in jobs:
            past=ref.prefix+len(job.model.live_slots)
            positions.extend(range(past,past+len(job.ids)))
            qp.append(len(positions))
            indices.extend(range(ref.prefix))
            if job.model.next_step or job.model.live_slots:
                # 在 Extend 内核中，当前 token 属于新 K/V，不能再作为历史读一次。
                slots=job.model.live_slots if extend else job.model.live_slots+job.slots
                indices.extend(ref.prefix+s for s in slots)
            kp.append(len(indices))
        return cls(lengths,steps,positions,qp,kp,indices,histories,ref.prefix)

    @property
    def mixed(self):
        return 0 in self.steps and any(self.steps)

    def metadata(self):
        return dict(lengths=self.lengths,steps=self.steps,positions=self.positions,query_offsets=self.qptr,kv_offsets=self.kvptr,
                    kv_indices=self.indices,logits_rows=[x-1 for x in self.qptr[1:]])

    def forward(self,jobs,root,compiler):
        ref=jobs[0].model
        # 用现有共享会话绑定整个批次。批次本身不持有权重或 KV 的独立副本。
        base=ref.shared or ref
        # 单个续块仍用单请求的编译产物，历史由布局单独绑定。
        archive,plans,n=(base.archive,base.plans,self.queries[0]) if self.size==1 else (
            root,Path(root)/"plans",max(self.lengths))
        f=Forward(archive,compiler,plans,n,ref.layers,self.step,
                  ref.placement,prefix=ref.prefix,profile=ref.hardware,shared=base,
                  kv_capacity=ref.kv_capacity,rope_capacity=ref.rope_capacity,batch=self,adaptive=ref.adaptive)
        f.next_step=self.step
        f.live_slots=list(self.histories)
        f.occupied=set(self.histories)
        return f

    def publish(self,jobs):
        # 只在整批输出和供数事务都完成后，更新各请求独立的生成进度。
        for job in jobs:
            f=job.model
            f.live_slots.extend(job.slots)
            f.occupied.update(job.slots)
            f.custom_slots=True
            # 中间块只发布 KV。最后一块完成时才进入首步 Decode。
            if f.next_step or len(f.live_slots)==f.tokens:
                f.next_step+=1
