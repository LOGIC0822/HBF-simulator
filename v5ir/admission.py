"""容量只决定哪些请求能进批。到达、分块、合批和生成顺序由 hisim 决定。"""
import heapq
import json
import subprocess

from .hardware import PAGE
from .ir import require
from .spill import FRAME


def contiguous_pages(tokens, chunk):
    """从偶数槽开始连续分配。不同前向即使只写同一页的另一半也要重新传输。"""
    chunk=chunk or tokens
    rounds,tail=divmod(tokens,chunk)
    # 奇数长度每块占 ceil(chunk/2) 页，偶数长度的块总是从偶数槽起步。
    pages=(chunk+1)//2
    end=((rounds*chunk)%2+tail+1)//2 if tail else 0
    return rounds*pages+end,max(pages if rounds else 0,end)


def workspace_bound(s,rows,width,longest):
    """Qwen3 BF16 的逐层复用上界。融合 Attention 网格按批内最长行数补齐。"""
    tile_rows=min(rows,max(longest))
    frames=width*32*((tile_rows+127)//128)
    # 每行的 embedding、Norm、QKV、K/V 打包、Attention、O、MLP 和两份 Down。
    dense=rows*(8+8+12+4+8+8+48+24+16)*1024
    # 每个请求的 logits、归约、信号量、行元数据和对齐余量，以及两份历史索引。
    context=len(s.get("prefix_ids",()))+max(r["tokens"]+r["decode_steps"] for r in s["requests"])
    overhead=width*((2<<20)+16*context+2*PAGE*s["layers"])+rows*1024
    return ((dense+frames*FRAME*4+overhead+PAGE-1)//PAGE)*PAGE


def prepare(settings, workspace_mib):
    """按实际权重和前缀布局确定静态占用。探测只建一行，不发射内核。"""
    from .forward import Forward
    s=settings
    specs=s["requests"]
    prefix=len(s["prefix_ids"])
    context=max(x["tokens"]+x["decode_steps"] for x in specs)+prefix
    model=Forward(s["archive"],s["compiler"],s["plans"],1,s["layers"],0,
                  s["placement"],prefix=prefix,profile=s["hardware"],
                  rope_capacity=context,decode_only=True)
    b=model.session.budget.fixed
    static=b["persistent_hbm_B"]-b["online_kv_reserved_B"]
    remote=b["hbf_source_B"]
    model.program.close()
    sdk=None
    if remote or s["hardware"]["hybrid"]["kv_writeback"]!="off":
        proc=subprocess.run([s["worker"],"--sdk-capacity"],text=True,capture_output=True,
                            check=True,timeout=30)
        sdk=int(next(line.split()[1] for line in proc.stdout.splitlines()
                     if line.startswith("v5-sdk-bytes ")))
    return plan(s,static,b["staged_reserved_B"],remote,sdk,workspace_mib)


def plan(s, static, staged, remote, sdk, workspace_mib):
    specs=s["requests"]
    hw=s["hardware"]
    h=hw["hybrid"]
    width=s["max_running"]
    chunk=s.get("chunk_size",0)
    layers=s["layers"]
    unit=2*PAGE*layers      # 各层 K 和 V 各一页，每页两个 token
    longest=sorted((r["tokens"] for r in specs),reverse=True)[:width]
    rows=max(width,min(chunk or sum(longest),sum(longest)))
    if workspace_mib is None:
        workspace=workspace_bound(s,rows,width,longest)
    else:
        require(type(workspace_mib) is int and workspace_mib>0,"workspace must be positive")
        workspace=workspace_mib<<20
    hbm=hw["hbm"]["capacity_B"]-static-staged-workspace
    require(hbm>=unit,"HBM cannot fit fixed objects, workspace and one KV page pair")
    hbf=h["hbf_capacity_B"]
    if sdk is not None:
        hbf=min(sdk,hbf) if hbf is not None else sdk
    require(hbf is None or remote<=hbf,"static HBF objects exceed device capacity")
    logical=s["kv_capacity"]
    slots=logical if h["kv_offload"] else min(logical,(hbm//unit)*2)
    full=sum(x["tokens"]+x["decode_steps"] for x in specs)
    write=h["kv_writeback"]!="off"
    managed=h["kv_offload"] or h["kv_async"]
    # 旧同步协议不归还 HBF 页，等待请求结束无法解决空间不足。
    hbf_free=hbf-remote if hbf is not None else None
    tight=write and hbf_free is not None and unit*full>hbf_free
    # 固定捕获强制所有 Prefill 同轮提交。连续到达和自适应批次没有这个保证。
    packed=bool(s.get("batch_ir") and not s.get("adaptive") and not s.get("continuous"))
    # 同步追加写不能依靠回收。容量紧时可让独立请求依次使用从零开始的连续槽。
    ordered=tight and not managed and not packed
    if ordered:
        pages=sum(contiguous_pages(x["tokens"],chunk)[0]+x["decode_steps"] for x in specs)
        require(unit*pages<=hbf_free,
                "append-only HBF reservation exceeds capacity, enable --kv-async or --kv-offload")
    result=dict(fixed_hbm_B=static,staged_B=staged,workspace_B=workspace,
                workspace_policy="estimated" if workspace_mib is None else "fixed",
                hbm_kv_B=hbm,hbf_static_B=remote,sdk_capacity_B=sdk,hbf_kv_B=hbf_free,
                logical_slots=logical,device_slots=slots,unit_B=unit,chunk=chunk,
                writing=write,offload=h["kv_offload"],managed=managed,
                ordered_append=ordered,packed=packed,compact=slots<logical or tight or
                (write and (width==1 or packed)) or (h["kv_offload"] and rows*unit>hbm))
    for x in specs:
        demand=estimate(result,[x],{},0)
        require(not demand["blocked"],f"request {x['id']} alone exceeds {demand['blocked']} admission budget")
    if packed:
        # 固定捕获的批次不能任意拆分。
        demand=estimate(result,specs,{},0)
        require(not demand["blocked"],"capacity-limited batch needs --adaptive-ir")
    return result


def estimate(plan, members, histories, live_hbf):
    """按已发布页和未完成部分计算上界，确保已接纳的 Decode 可以继续。"""
    chunk=plan["chunk"]
    unit=plan["unit_B"]
    total=left=burst=0
    for x in members:
        n=x["tokens"]
        length=n+x["decode_steps"]
        done=len(histories.get(x["id"],()))
        total+=length
        left+=length-done
        burst+=max(1,n-done)
    # 单独从空池开始时，连续分配使同轮相邻 token 可以共页。
    # 多请求交错或分块边界未知时，每行最多触及一对 K/V 页。
    if plan["compact"] and not histories and (len(members)==1 or plan.get("packed")):
        pages,burst=contiguous_pages(burst,chunk)
        left=pages+sum(x["decode_steps"] for x in members)
        # 即使 Prefill 能共页，后续批宽变化时也要为每个活跃 Decode 留出空间。
        burst=max(burst,sum(x["decode_steps"]>0 for x in members))
    if chunk:
        burst=min(max(chunk,len(members)),burst)
    hbm=(burst if plan["offload"] else (total+1)//2)*unit
    hbf=live_hbf+(left*unit if plan["writing"] else 0)
    blocked=""
    if total>plan["device_slots"] or hbm>plan["hbm_kv_B"]:
        blocked="HBM"
    elif (plan.get("ordered_append") and len(members)>1) or (
            plan["hbf_kv_B"] is not None and hbf>plan["hbf_kv_B"]):
        blocked="HBF"
    return dict(blocked=blocked,hbm_need_B=hbm,hbf_need_B=hbf,live_hbf_B=live_hbf,
                reserved_tokens=total)


class Admission:
    def __init__(self,settings,out):
        self.plan=settings["admission"]
        self.spec={x["id"]:x for x in settings["requests"]}
        self.path=out/"admission.jsonl"
        self.pool=list(range(self.plan["device_slots"])) if self.plan["compact"] else None
        self.bound={}
        self.deferred={"HBM":0,"HBF":0}
        self.peak=0

    def allow(self,rid,pending,histories,live_hbf,at):
        candidates=list(dict.fromkeys([*histories,*pending,rid]))
        need=estimate(self.plan,[self.spec[k] for k in candidates],histories,live_hbf)
        reason=need["blocked"]
        if reason:
            require(len(candidates)>1,"capacity denied the only runnable request")
            self.deferred[reason]+=1
        self.log("defer" if reason else "eligible",at,request=rid,members=candidates,**need)
        return not reason

    def bind(self,raw):
        require(len(set(raw))==len(raw) and self.bound.keys().isdisjoint(raw),"duplicate logical KV")
        if self.pool is not None:
            require(len(raw)<=len(self.pool),"KV physical pool exhausted")
            rows=[heapq.heappop(self.pool) for _ in raw]
        else:
            rows=list(raw)
        self.bound.update(zip(raw,rows,strict=True))
        self.peak=max(self.peak,len(self.bound))
        return rows

    def release(self,raw,rows):
        require([self.bound[k] for k in raw]==rows,"KV binding changed at retirement")
        for k in raw:
            slot=self.bound.pop(k)
            if self.pool is not None:
                heapq.heappush(self.pool,slot)

    def log(self,event,at,**fields):
        with self.path.open("a") as stream:
            stream.write(json.dumps(dict(event=event,time_fs=at,**fields))+"\n")
