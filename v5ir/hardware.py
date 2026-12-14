"""Hardware inputs shared by the two v5 request front ends. Sizes are bytes."""
import json
import math
from pathlib import Path

from .ir import require

DEFAULT = Path(__file__).resolve().parents[1] / "configs/v5/hardware.json"
PAGE = 4096


def _unique(pairs):
    require(len(pairs)==len(dict(pairs)), "duplicate hardware field")
    return dict(pairs)


def _merge(base, changes, key=""):
    require(isinstance(changes, dict), f"expected object at {key}")
    for k, v in changes.items():
        require(k in base, f"unknown hardware field {key}{k}")
        if isinstance(base[k], dict):
            _merge(base[k], v, key+k+".")
        else:
            require(not isinstance(v,(list,dict)), f"expected scalar at {key}{k}")
            base[k] = v


def hardware(overrides=None, *, capacity=None):
    """Normalize a complete profile or a partial overlay. Never mutate the input."""
    h = json.loads(DEFAULT.read_text(), object_pairs_hook=_unique)
    if overrides is not None:
        _merge(h, overrides)
    b, m, l = h["hybrid"], h["hbm"], h["l2"]
    require(b["kv_writeback"] in ("off","save","direct","staged"),"invalid KV writeback mode")
    writing=b["kv_writeback"]!="off"
    require(not b["kv_async"] or writing,"asynchronous writes require KV writeback")
    require(not b["kv_offload"] or b["kv_writeback"] in ("direct","staged"),
            "releasing local KV requires Direct or Staged history")
    if b["tx_capacity_B"] is None:
        b["tx_capacity_B"]=32*PAGE if writing else 0
    if capacity is not None:
        require(type(capacity) is int and capacity>0, "invalid shared capacity shortcut")
        b["lhb_capacity_B"] = b["replica_capacity_B"] = capacity
    for section, values in h.items():
        for k, v in values.items():
            if section=="hybrid" and k in ("kv_async","kv_offload"):
                require(type(v) is bool,f"invalid {section}.{k}")
                continue
            if type(v) is str and k in ("mapping", "backend", "placement", "replacement", "return_organization", "kv_writeback"):
                continue
            if type(v) is dict:
                for f, x in v.items():
                    if f == "max_in_flight":
                        require(type(x) is int and 0 < x < 2**32, f"invalid {k}.{f}")
                    else:
                        require(type(x) in (int,float) and math.isfinite(x) and
                                (x>0 if f=="gbps" else x>=0), f"invalid {k}.{f}")
            elif k in ("bandwidth_GBs","lookup_ns","slice_GBs","sum_slice_GBs","propagation_ns",
                       "read_to_write_ns","write_to_read_ns","latency_ns","gbps"):
                require(type(v) in (int,float) and math.isfinite(v) and
                        (v>0 if k.endswith("GBs") or k=="gbps" else v>=0), f"invalid {section}.{k}")
            elif section=="hybrid" and k in ("sram_capacity_B","hbf_capacity_B") and v is None:
                continue
            else:
                require(type(v) is int and 0<=v<(2**52 if k.endswith("_B") else 2**32),
                        f"invalid {section}.{k}")
    require(all(x>0 for x in h["gpu"].values()) and h["gpu"]["packet_bytes"]%32==0,
            "invalid GPU profile")
    require((l["ways"],l["partitions"],l["slices"],l["placement"],l["replacement"],
             l["return_organization"])==(16,2,80,"xor","LRU","per-slice") and
            l["capacity_B"]==40<<20 and l["sum_slice_GBs"]==l["slice_GBs"]*80 and
            min(l["fill_slots_per_slice"],l["descriptors_per_slice"],l["readers_per_fill"])>0 and
            l["fill_bytes_per_slice"]>=256 and l["fill_bytes_per_slice"]%256==0,
            "unsupported L2 geometry, credits or bandwidth")
    require(m["backend"]=="fast_grouped" and m["mapping"] in ("xor","linear")
            and 1<=m["groups"]<=40 and (m["mapping"]!="xor" or m["groups"]&(m["groups"]-1)==0)
            and 32<=m["stripe_B"]<=PAGE and PAGE%m["stripe_B"]==0
            and m["quantum_B"]>=32 and m["quantum_B"]%32==0 and m["queue_entries_per_direction"]
            and m["capacity_B"]>0 and m["capacity_B"]%PAGE==0, "invalid HBM profile")
    cost = h["service"]
    require(cost["direction_run_grants"] <= m["queue_entries_per_direction"] and
            cost["sfu_per_cycle"] and cost["shared_B_per_cycle"] and
            cost["immutable_merge_B"] <= PAGE, "invalid service profile")
    require(h["gpu_return"]["max_in_flight"] and b["device_credits"] and b["immutable_page_B"]==PAGE,
            "invalid credits or HBF page size")
    for k in ("lhb_capacity_B","rx_capacity_B","tx_capacity_B","replica_capacity_B","sram_capacity_B","hbf_capacity_B"):
        require(b[k] is None or b[k]%PAGE==0, f"{k} must be page aligned")
    require(min(b["l2_fill_capacity_B"], b["gpu_receiver_capacity_B"])>=256,
            "insufficient L2 fill or return space")
    require((b["tx_capacity_B"]>0)==writing, "TX pages require KV writeback and vice versa")
    need=b["rx_capacity_B"]+b["lhb_capacity_B"]+b["tx_capacity_B"]
    if b["sram_capacity_B"] is None:
        b["sram_capacity_B"]=need
    require(need<=b["sram_capacity_B"], "RX + LHB + TX exceed SRAM")
    return h


def add_hardware_args(parser):
    parser.add_argument("--kv-writeback",choices=("off","save","direct","staged"),nargs="?",const="save",
                        help="save new KV after each forward, optionally reading history from HBF")
    parser.add_argument("--kv-async",action="store_true",help="overlap KV writes with subsequent GPU work")
    parser.add_argument("--kv-offload",action="store_true",help="release local KV backing at the forward fence")
    parser.add_argument("--tx-pages",type=int,help="4 KiB SRAM slots for KV writes (default 32 when enabled)")
    parser.add_argument("--hardware",type=Path,help="v5 hardware JSON, complete or partial")
    parser.add_argument("--capacity-mib",type=int,help="legacy shortcut for both LHB and replica pools")
    parser.add_argument("--lhb-mib",type=int,help="Direct cache size")
    parser.add_argument("--replica-mib",type=int,help="Staged HBM budget")


def from_args(args):
    obj={} if not args.hardware else json.loads(args.hardware.read_text(),object_pairs_hook=_unique)
    require(isinstance(obj,dict) and isinstance(obj.get("hybrid",{}),dict),"invalid profile")
    require(args.capacity_mib is None or (args.lhb_mib is None and args.replica_mib is None),
            "choose --capacity-mib or individual pool sizes")
    b=obj.setdefault("hybrid",{})
    if args.kv_writeback is not None:
        b["kv_writeback"]=args.kv_writeback
        if args.kv_writeback=="off":
            b["tx_capacity_B"]=0
    if args.kv_async:
        b["kv_async"]=True
    if args.kv_offload:
        b["kv_offload"]=True
    if args.tx_pages is not None:
        require(args.tx_pages>0, "TX needs a positive page count")
        b["tx_capacity_B"]=args.tx_pages*PAGE
    for k, val in (("lhb_capacity_B",args.lhb_mib),("replica_capacity_B",args.replica_mib)):
        if val is not None:
            b[k]=val<<20
    return hardware(obj,capacity=None if args.capacity_mib is None else args.capacity_mib<<20)


def legacy_pool(profile, route):
    """Single-route diagnostic formats only have one cache-size field."""
    key = "replica_capacity_B" if route=="staged" else "lhb_capacity_B"
    return profile["hybrid"][key]


class RequestMemory:
    """Persistent storage and one reusable workspace, bounded by physical HBM."""
    def __init__(self, session, model):
        h = session.hw
        b = h["hybrid"]
        remote, direct = session.remote, session.direct_end
        mode=b["kv_writeback"]
        staging=remote>direct or mode=="staged"
        self.staged = b["replica_capacity_B"] if staging else 0
        require(not (direct or mode=="direct") or b["lhb_capacity_B"]>=PAGE, "Direct requires at least one LHB page")
        require(not staging or min(b["rx_capacity_B"], self.staged)>=PAGE,
                "Staged requires at least one RX page and one HBM replica page")
        require(b["hbf_capacity_B"] is None or remote<=b["hbf_capacity_B"], "HBF source capacity exceeded")
        self.limit = remote + h["hbm"]["capacity_B"] - self.staged
        self.base = self.peak = session.arena
        self.remote = remote
        self.permanent = len(session.objects)
        self.last = self.permanent
        self.step = None
        self.temporary = []
        self.scratch = {}
        self.reused = 0
        self.workspace_reservation = None
        def allocated(suffixes):
            return sum(((x.count*w+PAGE-1)//PAGE)*PAGE for _,x,w,_ in session.objects.values()
                       if x.placement=="local" and x.allocation.endswith(suffixes))
        self.kv = allocated(("kv.k", "kv.v"))
        self.online = {name for name in session.objects if name.endswith(("kv.k","kv.v"))}
        slots=getattr(model,"kv_capacity",model.tokens+model.limit)
        require(self.kv == model.layers*2*((slots+1)//2)*PAGE,
                "live KV reservation disagrees with bound tensors")
        self.prefix = allocated(("prefix.k","prefix.v"))
        self.offload=b["kv_offload"]
        self.managed=self.offload or b["kv_async"]
        # 地址空间保留全长逻辑槽，物理 HBM 只为本轮新增 KV 的不同页提供空间。
        self.virtual_kv=self.kv if self.offload else 0
        self.limit+=self.virtual_kv
        require(self.base<=self.limit, "HBM capacity exceeded by persistent objects and Staged reservation")
        self.resident=self.base-remote-self.virtual_kv
        self.charge=0
        self.physical_peak=self.resident+self.staged
        self.fixed = dict(workspace_layout="layer_slots", hbm_capacity_B=h["hbm"]["capacity_B"], hbf_source_B=remote,
                          direct_source_B=direct, staged_source_B=remote-direct,
                          local_weight_B=self.resident-self.kv+self.virtual_kv-self.prefix, local_prefix_B=self.prefix,
                          online_kv_reserved_B=self.kv-self.virtual_kv, persistent_hbm_B=self.resident,
                          staged_reserved_B=self.staged, workspace_limit_B=self.limit-self.base,
                          sram_capacity_B=b["sram_capacity_B"], lhb_capacity_B=b["lhb_capacity_B"],
                          rx_capacity_B=b["rx_capacity_B"])
        if mode!="off":
            self.kv_slots=slots
            self.kv_tensors=[(session.objects[buf.allocation][0],buf.base)
                             for _,pair in model.persistent for buf in pair]
            require(len(self.kv_tensors)==model.layers*2, "missing KV tensor binding")
            self.fixed.update(tx_capacity_B=b["tx_capacity_B"],kv_writeback=mode,
                              hbf_capacity_B=b["hbf_capacity_B"])

        if self.managed:
            self.fixed.update(kv_async=b["kv_async"],kv_offload=b["kv_offload"],online_kv_virtual_B=self.kv)

    def set_admission(self, plan):
        b=self.fixed
        require(plan["fixed_hbm_B"]==b["persistent_hbm_B"]-b["online_kv_reserved_B"]
                and plan["staged_B"]==self.staged and plan["hbf_static_B"]==self.remote
                and plan["workspace_B"]+plan["hbm_kv_B"]+self.staged+plan["fixed_hbm_B"]
                    ==b["hbm_capacity_B"], "preflight and runtime capacity differ")
        self.workspace_reservation=plan["workspace_B"]
        self.fixed["admission_workspace_B"]=self.workspace_reservation

    def begin(self, s, step,slots=None):
        require(self.step is None and not s.launches,"previous workspace still in use")
        if self.offload:
            require(slots and len(set(slots))==len(slots), "missing or duplicate KV reservation")
            self.charge=len({slot//2 for slot in slots})*len(self.kv_tensors)*PAGE
            require(self.base+self.charge<=self.limit,"HBM cannot hold current KV pages")
        self.step=step
        s.arena=self.base

    def reserve(self, s, name, size, scratch=None):
        # 复用范围限定在当前前向的同一执行流。每次绑定新 ID，旧 ID 即刻停止用于建图。
        # 已生成的节点仍按物理区间建立依赖，执行时必须等最后一个消费者完成。
        key=(s.scope,scratch,size)
        prior=self.scratch.get(key) if scratch is not None else None
        base=prior[0] if prior else s.arena
        end=base+size
        require(self.step is not None and end+self.charge<=self.limit, f"HBM workspace exhausted at {name}")
        if self.workspace_reservation is not None:
            require(end-self.base<=self.workspace_reservation,
                    f"workspace reservation exhausted at {name}, increase --workspace-mib")
        if prior:
            del s.visible[prior[1]]
            self.reused+=size
        if scratch is not None:
            self.scratch[key]=(base,name)
        self.temporary.append(name)
        self.peak=max(self.peak,end)
        return base

    def finish(self, s):
        # 所有批次已确认，下一步可重用地址。逻辑分配 ID 永不重用，持久 KV 的可见性不变。
        require(self.step is not None and not s.launches,"workspace release before device acknowledgement")
        self.physical_peak=max(self.physical_peak,self.resident+self.staged+s.arena-self.base+self.charge)
        report=dict(step=self.step, first_id=self.last+1, last_id=len(s.objects),
                    workspace_B=s.arena-self.base, workspace_peak_B=self.peak-self.base,
                    workspace_reused_B=self.reused,
                    hbm_peak_B=self.physical_peak,
                    hbm_free_at_peak_B=self.fixed["hbm_capacity_B"]-self.physical_peak)
        if self.offload:
            report.update(kv_hbm_committed_B=self.charge,kv_hbm_released_B=self.charge,
                          kv_hbm_remaining_B=0)
            self.charge=0
        for name in self.temporary:
            s.visible.pop(name,None)
        self.scratch.clear()
        self.reused=0
        self.last=len(s.objects)
        self.temporary.clear()
        self.step=None
        s.arena=self.base
        return report

