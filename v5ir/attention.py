"""Qwen3-8B BF16 bindings for captured SM80 Triton kernels, single or packed sequences."""
import json
from math import ceil

from .checker import Bound
from .ir import require
from .triton import convert
from .runtime import sha


def resources(node):
    return {k:node[k] for k in ("block","grid","registers","smem")}


class Capture:
    def __init__(self,root,tokens):
        self.tokens = tokens
        self.root = root/f"t{tokens}"
        self.capture = json.loads((self.root/"captured.json").read_text())
        self.docs = {}
        self.cubins = {}

        # Keep the actual launch at each layer. In particular, the first
        # residual add is absent from layer zero.
        self.nodes = {}
        for phase, frames in self.capture.items():
            for item in frames[str(tokens)]["nodes"]:
                if item.get("layer") is None or item["kind"] != "KERNEL":
                    continue
                key=(phase,item["layer"],item["role"])
                require(key not in self.nodes, f"ambiguous layer launch {key}")
                self.nodes[key]=item

    def node(self,phase,role,layer_index=0):
        key=(phase,layer_index,role)
        require(key in self.nodes, f"missing layer launch {key}")
        return self.nodes[key]

    def triton(self,phase,role,layer_index=0):
        node = self.node(phase,role,layer_index)
        symbol = node["kernel"]
        if symbol not in self.docs:
            paths = list((self.root/"gpu/triton").glob("*/"+symbol+".ttir"))
            require(len(paths)==1, "missing or ambiguous compiler artifact")
            self.docs[symbol] = convert(paths[0])
            cubin = paths[0].with_suffix(".cubin")
            self.cubins[symbol] = sha(cubin) if cubin.is_file() else None
        doc = self.docs[symbol]
        r = doc["resources"]
        require(doc["name"]==symbol and node["block"]==[32*r["num_warps"],1,1] and
                r["shared"]==node["smem"], "kernel resources differ from capture")
        return doc,resources(node)


def rmsnorm(session,compiler,name,x,w,y):
    """The independently compiled row kernel, not the fused vendor implementation."""
    samples = json.loads((compiler/"inputs.json").read_text())
    sample = next(s for s in samples if s["name"]=="norm2")
    doc = convert(compiler/"norm2.ttir")
    require(x.count==y.count and w.count==sample["dims"][1]==4096 and x.count%4096==0,
            "unsupported RMSNorm shape")
    grid = [x.count//4096,1,1]
    r = doc["resources"]
    launch = dict(block=[32*r["num_warps"],1,1],grid=grid,registers=sample["regs"],smem=r["shared"])
    session.ir(name,Bound(doc,grid,dict(X=x,W=w,Y=y,N=w.count)),launch)


def attention(s,capture,name,phase,q,k,v,out,*,cached_k=None,cached_v=None,indices=None,splits=8,layer_index=0,controls=None,segments=None,query_stride=4096,batch=None):
    """Prefill reads the current extension plus an optional read-only prefix.
    Decode consumes a supplied KV view and publishes only active split ranges.
    """
    pre = phase=="prefill"
    bsz=batch.size if batch else 1
    length = out.count//4096
    require(phase in ("prefill","decode") and length and out.count%4096==0 and
            type(query_stride) is int and query_stride>=4096 and q.count==(length-1)*query_stride+4096 and
            k.count==v.count and k.count%1024==0 and 1<=splits<=8, "invalid QKV binding")
    if pre:
        require(length==(sum(batch.queries) if batch else getattr(capture,"query_rows",capture.tokens)) and k.count==length*1024 and
                (cached_k is None)==(cached_v is None),"invalid extension")
        count = cached_k.count//1024 if cached_k else 0
        if not count:
            # TTIR still has these pointer arguments, but the loop is empty.
            cached_k=s.allocate(name+".empty_k",1024,external=True)
            cached_v=s.allocate(name+".empty_v",1024,external=True)
        require(cached_k.count==cached_v.count==max(1,count)*1024,"prefix layout")
    else:
        require(length==bsz and cached_k is None and cached_v is None,"one Decode query per sequence")
        cached_k,cached_v,count = k,v,k.count//1024
    order = list(range(count)) if indices is None else list(indices)
    if batch:
        order=batch.indices
        require(controls is not None and batch.qptr[0]==0 and batch.qptr[-1]==length and
                all((0<q<=n if not i else q==1) for q,n,i in zip(batch.queries,batch.lengths,batch.steps,strict=True)) and
                batch.kvptr[0]==0 and batch.kvptr[-1]==len(order) and
                len(batch.kvptr)==bsz+1 and all(0<=i<count for i in order) and
                (0 in batch.steps)==pre, "invalid packed KV")
        for j,(lo,hi) in enumerate(zip(batch.kvptr,batch.kvptr[1:])):
            expected=batch.contexts[j]-(batch.queries[j] if pre else 0)
            require(hi-lo==expected and
                    order[lo:lo+batch.prefix]==list(range(batch.prefix)) and
                    len(set(order[lo:hi]))==hi-lo, "invalid sequence KV length")
    elif not pre and controls is not None:
        # The allocated KV span may contain holes. Only the pointer table's
        # active entries participate in softmax, regardless of the last slot.
        require(order and len(set(order))==len(order) and min(order)>=0 and max(order)<count,
                "invalid live KV index")
        count=len(order)
    else:
        require(len(order)==count and sorted(order)==list(range(count)), "expected KV token permutation")
    def control(key,data,width):
        if controls is not None:
            buf=controls[key]
            require(buf.data==data and s.objects[buf.allocation][2]==width,"invalid Attention control")
            return buf
        return s.allocate(name+"."+key,len(data),width,external=True,data=data)
    b = dict(kv_group_num=4,sm_scale=128**-0.5,k_scale=1.,v_scale=1.,sm_scale_withk=128**-0.5,
             stride_mid_ob=32*8*128,stride_mid_oh=8*128,stride_mid_os=128,
             K_Buffer=cached_k,V_Buffer=cached_v,kv_indptr=control("kvptr",batch.kvptr if batch else [0,count],4),
             kv_indices=control("indices",order or [0]*bsz,8))
    for key in ("q","o","k","v","buf_k","buf_v"):
        b["stride_"+key+"bs"] = 4096 if key in ("q","o") else 1024
        b["stride_"+key+"h"] = 128

    b["stride_qbs"]=query_stride

    def launch(role,suffix,grid):
        doc,r = capture.triton(phase,role,layer_index)
        require(grid==r["grid"], "capture grid mismatch")
        s.ir(name+suffix,Bound(doc,grid,b.copy()),r,cubin=capture.cubins[doc["name"]],
             segments=segments if role in ("prefill_attention","decode_attention_tiles") else None)

    if pre:
        b.update(Q_Extend=q,K_Extend=k,V_Extend=v,O_Extend=out,
                 qo_indptr=control("qptr",batch.qptr if batch else [0,length],8))
        launch("prefill_attention","",[bsz,32,ceil((max(batch.queries) if batch else length)/128)])
    else:
        partial = s.allocate(name+".partial",bsz*32*8*128,4,scratch="attention.partial")
        lse = s.allocate(name+".lse",bsz*32*8,4,scratch="attention.lse")
        b.update(Q=q,O=out,Att_Out=partial,Mid_O=partial,Att_Lse=lse,Mid_O_1=lse,
                 num_kv_splits=control("splits",[splits]*bsz,4))
        launch("decode_attention_tiles",".split",[bsz,8,8])
        launch("decode_attention_reduce",".reduce",[bsz,32,1])
