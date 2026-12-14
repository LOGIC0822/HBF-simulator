"""Qwen3 forward, including the captured non-block launches.

Only control values are materialized. Input token IDs are supplied by a trace
or caller. The output is a timed logits producer, never sampled token values.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .attention import attention, resources
from .ir import require
from .hardware import RequestMemory, hardware
from .qwen_layer import Tile, _stack, partition, row

VOCAB = 151936
DIM = 4096


class Forward:
    """A new invocation of step() binds only the next forward, on the same device."""
    def __init__(self, archive, compiler, plans, tokens, layers=36, max_decode=2,
                 placement=None, prefix=0, capacity=None, *, profile=None, shared=None, kv_capacity=None, rope_capacity=None, batch=None, decode_only=False, adaptive=False):
        require(type(prefix) is int and prefix>=0 and tokens+max_decode+prefix<=32768,
                "context exceeds single-request address budget")
        self.batch=batch
        self.decode_only=decode_only
        self.adaptive=adaptive
        self.archive,self.plans=Path(archive),Path(plans)
        self.derived=self.prefill_plans=None
        self.shared=shared
        self.kv_capacity=tokens+max_decode if kv_capacity is None else kv_capacity
        self.rope_capacity=tokens+max_decode+prefix if rope_capacity is None else rope_capacity
        require(type(self.kv_capacity) is int and self.kv_capacity>=tokens+max_decode and
                type(self.rope_capacity) is int and self.rope_capacity>=tokens+max_decode+prefix,
                "invalid shared pool dimensions")
        self.layers,self.tokens,self.limit,self.prefix=layers,tokens,max_decode,prefix
        require(placement is None or isinstance(placement,dict),"placement must map objects to paths")
        self.placement={} if placement is None else dict(placement)
        require(all(v in ("local","direct","staged") for v in self.placement.values()),
                "invalid placement route")
        self.route=next((v for v in ("direct","staged") if v in self.placement.values()),"local")
        self.hardware=hardware(profile,capacity=capacity)
        if shared is not None:
            require(shared.shared is None and shared.layers==layers and shared.prefix==prefix and
                    shared.hardware==self.hardware and shared.placement==self.placement and
                    self.kv_capacity==shared.kv_capacity and self.rope_capacity==shared.rope_capacity,
                    "incompatible shared device")
        capacity=self.hardware["hybrid"]["lhb_capacity_B"]
        self.program=_stack(Path(archive),Path(compiler),Path(plans),tokens,route=self.route,
                            target="oproj",decode_steps=max_decode,capacity=capacity,layers=layers,full=self)
        self.session=next(self.program)
        if shared is None:
            self.session.budget=RequestMemory(self.session,self)
        else:
            require(shared.session is self.session,"shared model acquired another session")
        self.memory=[]
        self.next_step=0
        self.failed=False
        self.claimed=False
        self.live_slots=[]
        self.occupied=set()
        self.custom_slots=False

    def bind(self,s,cap,sizes,label,plans):
        self.s,self.cap=s,cap
        if self.adaptive and not self.decode_only:
            from .adaptive import adapt_capture
            adapt_capture(cap,self,plans)
        self.network={ph:frames[str(cap.tokens)]["nodes"] for ph,frames in cap.capture.items()}
        # Fail fast if the capture changes the assumed single-request metadata flow.
        for phase,nodes in self.network.items():
            before=[x["kernel"] for x in nodes if x["role"]=="infrastructure_kernel"]
            scan=["DeviceScanInitKernel","DeviceScanKernel"]
            copy="unrolled_elementwise_kernel"
            fill="vectorized_elementwise_kernel"
            indices="create_flashinfer_kv_indices_triton"
            want=([copy,*scan,copy,indices,copy,*scan] if phase=="prefill" else
                  [*scan,copy,indices,fill,"get_num_kv_splits_triton",fill])
            require(before==["_small_copy_kernel",*want],"unsupported scheduler kernel sequence")
            tail=[x["role"] for x in nodes if x["layer"] is None and
                  not x["role"].startswith("infrastructure")]
            extra=["logit_meta","logit_scan_init","logit_scan","logit_select_index","logit_gather"]
            require(tail==["embedding","final_norm"]+(extra if phase=="prefill" else [])+
                    ["logits","logit_cast"],"unsupported output sequence")
        self.logits=json.loads((plans/(f"decode-b{self.batch.size}-logits.json" if self.batch and self.batch.size>1 else "decode-logits.json")).read_text())
        if self.shared is not None:
            self.weights,self.cached,self.norm=self.shared.weights,self.shared.cached,self.shared.norm
            return
        self.weights={}
        self.cached={}
        # One immutable arena. Selected local controls occupy the same prefix
        # as their remote counterparts in paired placement experiments.
        specs={}
        for j in range(self.layers):
            for role,n in sizes.items():
                specs[f"L{j}.{role}"]=[((j,role),label(j)+role+".weight",n)]
            if self.prefix:
                specs[f"L{j}.kv"]=[((j,t),label(j)+"prefix."+t,self.prefix*1024) for t in ("k","v")]
        for name in ("embedding","logits"):
            specs[name]=[(name,name+".weight",DIM*VOCAB)]
        require(not self.placement.keys()-specs.keys(),"unknown or inactive placement object")
        for mode in ("direct","staged","local"):
            for key in sorted(specs,key=lambda k:(k not in self.placement,k)):
                if self.placement.get(key,"local")!=mode:
                    continue
                for ident,name,n in specs[key]:
                    self.weights[ident]=s.allocate(name,n,external=True,source=True,route=mode)
        for j in range(self.layers):
            self.cached[j]=[self.weights[j,t] for t in ("k","v")] if self.prefix else []
        self.norm=s.allocate("final_norm.weight",DIM,external=True)

    def release_kv(self):
        """Forget published rows only after the last device fence. Keep physical cache state."""
        require(not self.failed and self.next_step==self.limit+1 and self.live_slots and
                self.session.budget.step is None, "premature KV release")
        from .session import merge
        rows=merge((t*2048,(t+1)*2048) for t in self.live_slots)
        remaining={}
        for _,kv in self.persistent:
            for buf in kv:
                keep=[]
                i=0
                for begin,end in self.session.visible[buf.allocation]:
                    while i<len(rows) and buf.base+rows[i][0]<end:
                        low,high=rows[i]
                        a,b=buf.base+low,buf.base+high
                        require(begin<=a<b<=end,"unpublished KV row at retirement")
                        if begin<a:
                            keep.append((begin,a))
                        begin=b
                        i+=1
                    if begin<end:
                        keep.append((begin,end))
                require(i==len(rows),"KV retirement outside live pool")
                remaining[buf.allocation]=keep
        self.session.visible.update(remaining)
        self.live_slots.clear()
        self.occupied.clear()

    def step(self,ids,submit,*,kv_slots=None):
        """Submit a prefill or one decode. A failed partial forward cannot be retried."""
        require(self.shared is None, "shared forward must run through the device batch")
        for name in self.segments(ids,kv_slots=kv_slots,standalone=True):
            submit(self.s,name)
        self.memory.append(self.session.budget.finish(self.session))

    def segments(self,ids,*,kv_slots=None,standalone=False):
        """The device owns one scratch arena until every request has completed."""
        require(not self.failed and self.next_step<=self.limit,"session closed or exhausted")
        self.ids=list(ids)
        require(not self.decode_only or self.next_step>0,"no standalone Prefill plan for this request")
        rows=self.batch.qptr[-1] if self.batch else (1 if self.next_step else self.tokens)
        require(len(self.ids)==rows and
                all(type(t) is int and 0<=t<VOCAB for t in self.ids),"invalid input token IDs")
        # Slots are layer-local token indices. They exclude the read-only
        # prefix. Never allow two live tokens to own the same physical row.
        base=len(self.live_slots)
        slots=list(kv_slots) if kv_slots is not None else list(range(base,base+len(self.ids)))
        require(len(slots)==len(self.ids) and
                all(type(x) is int and 0<=x<self.kv_capacity for x in slots) and
                len(set(slots))==len(slots) and self.occupied.isdisjoint(slots),
                "KV slots must be distinct unused positions in the live allocation")
        if standalone:
            self.session.budget.begin(self.session,self.next_step,slots)
        self.custom_slots |= kv_slots is not None
        self.current_slots=slots
        self.live_slots.extend(slots)
        self.occupied.update(slots)
        self.failed=True
        for name in ("input",*range(self.layers),"output"):
            require(next(self.program)==name,"unexpected forward segment")
            nodes=[x for x in self.nodes if x.get("layer")==name] if isinstance(name,int) else (
                self.head if name=="input" else self.tail)
            require(len(self.s.launches)==len(nodes),"capture coverage mismatch")
            for (m,_),x in zip(self.s.launches,nodes):
                require(m["role"]==x["role"] and m["layer"]==x["layer"] and
                        m.get("kind","KERNEL")==x["kind"],"unexpected captured operation")
                m["kind"]=x["kind"]
                m["captured_symbol"]=x["kernel"]
                if self.derived and self.phase=="prefill":
                    m["dispatch"]="derived"
            yield name
            self.s.launches.clear()
        self.next_step+=1
        self.failed=False

    def alloc(self,name,n,w=2,**kw):
        return self.s.allocate(self.label+name,n,w,**kw)

    def template(self,node,name,views,body,j=None,*,inplace=()):
        s=self.s
        transfer=node["kind"]!="KERNEL"
        r=resources(node) if not transfer else dict(grid=[1,1,1],block=[32,1,1],registers=1,smem=0)
        v={t:(b,s.objects[b.allocation][2]) for t,b in views.items()}
        def ctas():
            for i in range(math.prod(r["grid"])):
                g=Tile(v)
                body(g,i,math.prod(r["grid"]))
                yield g.ops
        s.events(self.label+name,v,r,ctas(),dict(origin="template",symbol=node["kernel"],
                   mapping="logical transfer" if transfer else "controlled dense layout"),inplace=inplace)
        self.mark(node,j)
        if transfer:
            m,data=s.launches[-1]
            s.launches[-1]=(m,data.replace(" variable "," transfer ",1))
            m["form"]="transfer"
            require(m["expected"]["write_B"]==node["bytes"],"transfer byte count")

    def mark(self,node,j=None):
        self.s.launches[-1][0].update(phase=self.phase,step=self.i,layer=j,
                                     role=node["role"],kind=node["kind"])

    def begin(self,i):
        self.i=i
        self.phase="decode" if i else "prefill"
        self.label=f"decode{i}." if i else "prefill."
        self.nodes=self.network[self.phase]
        self.head=self.nodes[:next(k+1 for k,x in enumerate(self.nodes) if x["role"]=="embedding")]
        self.tail=self.nodes[next(k for k,x in enumerate(self.nodes) if x["role"]=="final_norm"):]
        m=len(self.ids)
        self.m=m
        count=self.prefix+(self.tokens+i if i else 0)
        past=self.prefix+(self.tokens+i-1 if i else 0)
        self.controls={}
        # Copy five logical vectors. Actual pack/padding of scheduler metadata
        # is unknown, so only model the fields consumed by this workload.
        self.order=list(range(self.prefix))
        if i:
            self.order.extend(self.prefix+slot for slot in self.live_slots)
        data=[self.ids,list(range(past,past+m)),self.current_slots,[count]*m,[m]*m]
        b=self.batch
        bsz=b.size if b else 1
        if b:
            count=b.kvptr[-1]
            self.order=b.indices
            # 长度向量按请求记录，输入、位置和槽位按 token 记录。
            pad=[0]*(m-bsz)
            data=[self.ids,b.positions,self.current_slots,b.contexts+pad,b.queries+pad]
        keys=["ids","positions","slots","context","length"]
        src={k:self.alloc("in."+k,m,8,external=True,data=v) for k,v in zip(keys,data)}
        dst={k:self.alloc(k,m,8,data=v) for k,v in zip(keys,data)}
        self.positions=dst["positions"]
        self.slot_buffer=dst["slots"]
        self.scatter=np.asarray(self.current_slots,dtype=np.int64) if self.custom_slots else None
        def pack(g,k,total):
            name=keys[k%5]
            ix=partition(m,total//5,k//5)
            g.access(name,ix,[g.access("src_"+name,ix)])
        self.template(self.head[0],"pack",{**dst,**{"src_"+k:v for k,v in src.items()}},pack)
        prev=dst["context"]
        for z,node in enumerate(self.head[1:-1],1):
            # Single-request scan/split metadata. Publish the control buffers
            # into the identical views later bound to Attention's IR.
            spec=({3:("kvptr",[0,count],4),4:("indices",self.order or [0],8),
                   6:("splits",[8],4)} if i else
                  {4:("kvptr",[0,count],4),5:("indices",list(range(count)) or [0],8),
                   8:("qptr",[0,m],8)})
            if b:
                spec=({3:("kvptr",b.kvptr,4),4:("indices",b.indices or [0]*bsz,8),6:("splits",[8]*bsz,4)}
                      if i else {4:("kvptr",b.kvptr,4),5:("indices",b.indices or [0]*bsz,8),
                                 8:("qptr",b.qptr,8)})
                if node["kind"]=="MEMCPY":
                    spec[z]=("logit_lengths",b.queries,8)
            key,values,w=spec.get(z,(f"meta{z}",[count],node.get("bytes",8)))
            target=self.alloc(key,len(values),w,data=values)
            if z in spec and key!="logit_lengths":
                self.controls[key]=target
            views={"A":prev,"C":target}
            if key=="indices":
                views["map"]=self.alloc("request_slots",max(bsz,count),8,external=True)
            if key=="splits" or (not i and z==6):
                views["N"]=dst["context" if i else "length"]
            if node["kind"]=="MEMCPY":
                views["A"]=replace(prev,count=bsz,base=prev.base+8)
            def metadata(g,k,total):
                if b and key=="indices":
                    require(total==bsz,"unexpected KV index launch")
                    which=np.arange(b.kvptr[k],b.kvptr[k+1]) if b.indices else np.array([k])
                    boundary=g.access("A",np.array([k,k+1]))
                    if which.size:
                        g.access("C",which,[boundary,g.access("map",which)])
                    return
                dep=[g.access(t,np.arange(v.count if t!="N" else bsz)) for t,v in views.items() if t!="C"]
                if "Scan" in node["kernel"] or key=="splits":
                    dep=[g.compute(1,dep)]
                g.access("C",np.arange(len(values)),dep)
            self.template(node,f"metadata{z}",views,metadata)
            prev=target
        require(set(self.controls)=={"kvptr","indices","splits" if i else "qptr"},
                "missing Attention control")
        self.hidden=self.alloc("embedding",m*DIM)
        def gather(g,k,total):
            if i and b:
                ix=partition(DIM,total,k)
                for t in range(bsz):
                    token=g.access("ids",np.array([t]))
                    data=g.access("W",self.ids[t]*DIM+ix)
                    g.ops[data].deps.add(token)
                    g.access("Y",t*DIM+ix,[data])
                return
            if i:
                t,idx=0,partition(DIM,total,k)
            else:
                t,idx=k%m,partition(DIM,total//m,k//m)
            token=g.access("ids",np.array([t]))
            data=g.access("W",self.ids[t]*DIM+idx)
            g.ops[data].deps.add(token)
            g.access("Y",t*DIM+idx,[data])
        self.template(self.head[-1],"embedding",dict(ids=dst["ids"],W=self.weights["embedding"],Y=self.hidden),gather)

    def initialize_split(self,j,role,label):
        for x in self.nodes:
            if x["layer"]==j and x["role"]=="splitk_init:"+role:
                dest=self.s.allocate(label+"init."+role,x["bytes"],1,scratch=("split",role))
                self.template(x,f"L{j}.init.{role}",dict(C=dest),
                              lambda g,k,n:g.access("C",np.arange(dest.count),[]),j)
                return dest

    def attend(self,j,label,q,inputs,att,query_stride):
        cached=self.cached[j]
        kw=dict(indices=self.order)
        if self.batch and not self.i and self.batch.histories:
            # 新输入只读共享前缀，正在生成的序列还要读其历史在线 KV。
            # 这里仅为 TTIR 创建逻辑视图。提交前按页所在的真实缓冲区拆分。
            live=self.persistent[j][1]
            history=live
            if cached:
                kw["segments"]=dict(K_Buffer=(cached[0],live[0]),V_Buffer=(cached[1],live[1]))
                history=[replace(b,base=(1<<51)+(i<<40),count=b.count+cached[i].count)
                         for i,b in enumerate(live)]
            kw.update(cached_k=history[0],cached_v=history[1])
        elif cached and not self.i:
            kw=dict(cached_k=cached[0],cached_v=cached[1])
        if cached and self.i:
            kw["segments"]=dict(K_Buffer=(cached[0],inputs[0]),V_Buffer=(cached[1],inputs[1]))
            # Temporary disjoint views for compiler address expressions only.
            # Resolve every range to a real backing allocation before issue.
            inputs=[replace(b,base=(1<<51)+(idx<<40),count=b.count+p.count)
                    for idx,(p,b) in enumerate(zip(cached,inputs))]
        attention(self.s,self.cap,label+"attention",self.phase,q,*inputs,att,
                  layer_index=j,controls=self.controls,query_stride=query_stride,batch=self.batch,**kw)

    def finish(self,down,carry):
        m=self.m
        bsz=self.batch.size if self.batch else 1
        require("fused_add_rmsnorm" in self.tail[0]["kernel"],"unexpected final norm")
        hidden,residual=down,carry
        def normalize(g,k,total):
            ix=row(partition(m,total,k),DIM,0,DIM)
            value=g.compute(ix.size,[g.access("X",ix),g.access("R",ix)])
            g.access("S",ix,[value])
            w=g.access("W",np.arange(DIM))
            sq=g.compute(ix.size,[value])
            red=g.compute((DIM-1)*len(ix),[sq],"REDUCE",reduction_lanes=32,reduction_warps=4)
            g.access("Y",ix,[g.compute(2*ix.size+3*len(ix),[red,w])])
        self.template(self.tail[0],"final_norm",dict(X=down,R=carry,S=residual,W=self.norm,Y=hidden),normalize,inplace=("X","R"))
        if not self.i:
            idx=self.alloc("prompt_size",bsz,8,external=True,data=self.batch.queries if self.batch else [m])
            for x in self.tail[1:-3]:
                dst=self.alloc(x["role"],bsz,8)
                def calc(g,k,total):
                    a=g.access("A",np.arange(bsz))
                    g.access("Y",np.arange(bsz),[g.compute(bsz,[a])])
                self.template(x,x["role"],dict(A=idx,Y=dst),calc)
                idx=dst
            selected=self.alloc("last_hidden",bsz*DIM)
            def select(g,k,total):
                t=k%bsz
                ix=partition(DIM,total//bsz,k//bsz)
                at=g.access("I",np.array([t]))
                last=self.batch.qptr[t+1]-1 if self.batch else m-1
                a=g.access("X",last*DIM+ix)
                g.ops[a].deps.add(at)
                g.access("Y",t*DIM+ix,[a])
            self.template(self.tail[-3],"last_hidden",dict(I=idx,X=hidden,Y=selected),select)
            hidden=selected
        node=self.tail[-2]
        require(node["role"]=="logits" and self.logits["kernel"]["name"]==node["kernel"] and
                self.logits["kernel"]["resources"]==resources(node),"unmatched LM head")
        out=self.alloc("logits",bsz*VOCAB)
        self.s.gemm(self.label+"logits",self.logits,hidden,self.weights["logits"],out)
        self.mark(node)
        self.output=self.alloc("logits_fp32",bsz*VOCAB,4)
        def cast(g,k,total):
            ix=partition(bsz*VOCAB,total,k)
            g.access("Y",ix,[g.compute(ix.size,[g.access("X",ix)])])
        self.template(self.tail[-1],"logit_cast",dict(X=out,Y=self.output),cast)
