"""Build bounded kernel dependency graphs in launch order, with no wave barrier."""
from .ir import require


def validate_streams(rules):
    """hisim stream overrides only name kernels within the same Transformer layer."""
    require(isinstance(rules,dict) and rules and set(rules)<={"prefill","decode"},
            "expected prefill and/or decode stream rules")
    for phase in rules.values():
        require(isinstance(phase,dict) and phase,"empty stream rules")
        for role,cfg in phase.items():
            require(isinstance(role,str) and role and isinstance(cfg,dict) and
                    not set(cfg)-{"stream","after","submit_offset_fs"} and
                    isinstance(cfg.get("stream"),str) and cfg["stream"].strip(),
                    "expected stream, optional after and submit_offset_fs")
            names=cfg.get("after",[])
            require(isinstance(names,list) and all(isinstance(x,str) and x and x!=role for x in names),
                    "invalid predecessor role")
            offset=cfg.get("submit_offset_fs",0)
            require(type(offset) is int and 0<=offset<(1<<64)-1,"invalid submission offset")
    return rules


def assign_streams(lanes,rules):
    """Resolve role names into graph-local events before serializing a DAG."""
    index=0
    for lane in lanes:
        layers={}
        for m,_ in lane:
            phase,layer,role=m.get("phase"),m.get("layer"),m.get("role")
            if layer is not None and phase in rules:
                seen=layers.setdefault((phase,layer),{})
                rule=rules[phase].get(role)
                if rule:
                    after=rule.get("after",[])
                    require(all(x in seen for x in after),"missing or later event producer for "+role)
                    m.update(stream=rule["stream"],submit_offset_fs=rule.get("submit_offset_fs",0),
                             wait_for=sorted(set(m.get("wait_for",()))|{seen[x] for x in after}))
                seen[role]=index
            index+=1
        for (phase,_),seen in layers.items():
            require(set(rules[phase])<=seen.keys(),"unknown kernel role in "+phase+" stream plan")


def schedule(lanes):
    """Indices, event waits and offsets are local to one device submission.

    The caller declares any non-default stream, event waits and earliest release
    on launch metadata. Each per-request lane has its own FIFO by default.
    """
    ordered=[]
    tails={}
    issued=[]
    for lane,items in enumerate(lanes):
        fork=None
        for pos,(meta,text) in enumerate(items):
            i=len(ordered)
            role=meta.get("role")
            stream=meta.get("stream","main")
            require(isinstance(stream,str) and stream,"invalid stream label")
            waits=set(meta.get("wait_for",()))
            require(all(type(x) is int and 0<=x<i for x in waits),"wait must name an earlier launch")
            offset=meta.get("submit_offset_fs",0)
            require(type(offset) is int and 0<=offset<(1<<64)-1,"invalid submission offset")
            # 未指定 Stream 时沿用已核对的 K/V 分支。归并点由读写依赖确定。
            if fork is not None:
                require(role=="kv_pack_v" and meta.get("layer")==fork[0],"unpaired K/V branch")
                stream="v-pack"
                waits.update(fork[1])
                fork=None
            if (lane,stream) in tails:
                waits.add(tails[lane,stream])
            if (role=="kv_pack_k" and "stream" not in meta and
                    (pos+1>=len(items) or "stream" not in items[pos+1][0])):
                fork=(meta.get("layer"),waits.copy())
            tails[lane,stream]=i
            # 以真实地址区间检查 RAW、WAR 和 WAW。只读共享无需加边。
            writes=set(meta["store_views"])
            ranges=[]
            for t,(_,a,n,_) in meta["views"].items():
                parts=meta.get("kv_ranges",{}).get(t,[(a,a+n)])
                for lo,hi in parts:
                    require(a<=lo<hi<=a+n,"access outside DAG view")
                    ranges.append((lo,hi,t in writes))
            for j,earlier in enumerate(issued):
                if any((w or v) and a<d and c<b for a,b,w in ranges for c,d,v in earlier):
                    waits.add(j)
            issued.append(ranges)
            meta.update(dag_index=i,depends_on=sorted(waits),submit_offset_fs=offset,
                        execution_stream=f"{lane}/{stream}")
            ordered.append((meta,text))
        require(fork is None,"missing V pack")
    require(0<len(ordered)<=256,"invalid DAG window")
    return ordered
