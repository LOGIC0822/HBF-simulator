"""Replay MoE expert placement and scheduling through the dev event/SSN backend."""

from argparse import ArgumentParser
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import statistics

import numpy as np

from common import write_csv, write_json
from moe_model import Deployment, OPS, PEAK, COMPUTE_EFF
from replay import FS_PER_MS, MIB, PAGE, Plan
from routes import CONTEXT, PROFILES

MODELS = Path(__file__).resolve().parent / "models"
HBF_RATED = 1536
APP_OPERATORS = ("qkv_proj", "attention", "o_proj", "router", "norm_residual", "dense_mlp")


@dataclass(frozen=True)
class Case:
    profile: str
    phase: str
    batch: int
    mode: str
    tp: int
    route: str
    cache: str = "per-layer"
    prefetch: str = "intra"
    startup: str = "warm"
    max_kib: int = 128
    prime: bool = True
    rank: int = 0

    @property
    def name(self):
        return ".".join(str(value) for value in vars(self).values())


def quantiles(values, prefix):
    if not values:
        return {}
    values = sorted(values)

    def q(p):
        position = (len(values) - 1) * p / 100
        low = int(position)
        return values[low] + (values[min(low + 1, len(values)-1)] - values[low]) * (position-low)

    return {f"{prefix}_p{p}_ms": q(p) for p in (50, 95, 99)}


def routes_for_rank(bank, n, rank):
    """Preserve first occurrence of each unique local expert and token counts."""
    groups = []
    for sample in bank:
        layers = []
        for tokens in sample:
            counts = Counter(int(x) // n for x in tokens.flat if int(x) % n == rank)
            layers.append(counts)
        groups.append(layers)
    return groups


class ExpertCache:
    """Identical total slots for global LRU, per-layer LRU and offline Belady."""

    def __init__(self, policy, per_layer, groups, warm):
        self.per_layer = per_layer
        self.policy = policy
        self.capacity = per_layer * len(groups[0])
        self.entries = [OrderedDict() for _ in groups[0]] if policy == "per-layer" else [OrderedDict()]
        self.future = defaultdict(deque)
        self.position = 0
        if policy == "oracle":
            for layers in groups:
                for layer, selected in enumerate(layers):
                    for expert in selected:
                        self.future[layer, expert].append(self.position)
                    self.position += 1
            self.position = 0
        for layers in warm:
            for layer, selected in enumerate(layers):
                self.access(layer, selected, warm=True)

    def resident(self, layer, expert):
        return (layer, expert) in self.entries[layer if self.policy == "per-layer" else 0]

    def access(self, layer, selected, warm=False):
        entries = self.entries[layer if self.policy == "per-layer" else 0]
        limit = self.per_layer if self.policy == "per-layer" else self.capacity
        hits = [expert for expert in selected if (layer, expert) in entries]
        misses = [expert for expert in selected if (layer, expert) not in entries]
        for expert in selected:
            tag = layer, expert
            if self.policy == "oracle" and not warm:
                assert self.future[tag].popleft() == self.position
            entries[tag] = None
            entries.move_to_end(tag)
        while len(entries) > limit:
            if self.policy == "oracle" and not warm:
                victim = max(entries, key=lambda tag: self.future[tag][0] if self.future[tag] else float("inf"))
                del entries[victim]
            else:
                entries.popitem(last=False)
        if not warm:
            self.position += 1
        return hits, misses, [expert for expert in misses if (layer, expert) in entries]


def make_plan(case, cfg, groups, warm):
    base = cfg.base_rows()
    local = max(cfg.weight_fixed + cfg.kv_bytes + cfg.workspace, PAGE)
    physical_credits = 4096 * PAGE
    staged_space = (cfg.scratch if case.route == "staged" else 0) or physical_credits
    reserved = cfg.weight_fixed + cfg.kv_bytes + cfg.workspace + cfg.exp * cfg.slots * cfg.ml
    local_map = max(local, cfg.exp * cfg.local * cfg.ml, 16 * cfg.cap)
    plan = Plan(case.route, cfg.backing, local_map, reserved, staged_space,
                hbm_capacity=cfg.cap, hbm_gbps=int(cfg.bw / 1e9), object_bytes=cfg.exp,
                max_kib=case.max_kib, rx_prime=case.prime, stream_remote=True)
    cache = ExpertCache(case.cache, cfg.slots, groups, warm if case.startup == "warm" else [])
    full_resident = cfg.slots == cfg.local
    if full_resident:
        plan.mapped = 0
    history = [sum((Counter(arr[layer]) for arr in warm), Counter()) if case.startup == "warm"
               else Counter() for layer in range(cfg.ml)]
    step_jobs = []
    trace = []
    operators = []
    previous = None

    def span(layer, expert):
        return ((layer * cfg.local + expert) * cfg.exp, cfg.exp)

    def combine(deps):
        return plan.add("C", 0, deps)

    def operator(layer, op, deps, step, flops=None, traffic=None):
        values = base[layer, OPS.index(op)]
        comp = values[0] if flops is None else flops / (PEAK * COMPUTE_EFF) * 1000
        bytes_ = int(values[7] if traffic is None else traffic)
        stop = [plan.add("C", round(comp * FS_PER_MS), deps)] if comp else []
        if bytes_:
            stop.append(plan.spans("L", [(0, bytes_)], deps))
        if values[3]:
            stop.append(plan.add("C", round(values[3] * FS_PER_MS), deps))
        ready = stop[0] if len(stop) == 1 else combine(stop or deps)
        operators.append((step, layer, op, deps[0], ready, comp, bytes_, values[3]))
        return ready

    for step, layers in enumerate(groups):
        start = plan.add("C", 0, () if previous is None else (previous,))
        before = operator(cfg.layers, "embedding", (start,), step)
        planned = defaultdict(list)
        for layer in range(cfg.layers):
            for op in APP_OPERATORS[:3] + ("norm_residual",):
                before = operator(layer, op, (before,), step)
            if layer < cfg.dense:
                before = operator(layer, "dense_mlp", (before,), step)
                before = operator(layer, "comm", (before,), step)
                continue
            index = layer - cfg.dense
            selected = layers[index]
            before = operator(layer, "router", (before,), step)
            hits, misses, new = ((list(selected), [], []) if full_resident
                                  else cache.access(index, selected))
            history[index].update(selected)
            local_dep = plan.spans("L", [span(index, e) for e in hits], (before,)) if hits else before
            shared = operator(layer, "shared_expert", (before,), step)
            gate = combine((shared, local_dep))
            remote_after = gate if case.prefetch == "none" else before
            remote = plan.spans("R", [span(index, e) for e in misses], (remote_after,)) if misses else None
            core_begin = gate if remote is None else combine((gate, remote))
            supplied = planned.pop(index, [])
            depth = {"k1": 1, "k2": 2, "k4": 4, "oracle": 4}.get(case.prefetch, 0)
            # Four slots are reserved for look-ahead. Direct uses a bounded LHB and only
            # queues a complete expert when one fits while leaving room for demand pages.
            if case.route == "direct":
                depth = min(depth, (plan.lhb - PAGE) // cfg.exp)
            if depth and not full_resident:
                outstanding = sum(map(len, planned.values()))
                for target in range(index + 1, min(cfg.ml, index + depth + 1)):
                    if outstanding == depth:
                        break
                    entries = planned[target]
                    if entries:
                        continue
                    choices = layers[target] if case.prefetch == "oracle" else history[target]
                    possible = [e for e in choices if not cache.resident(target, e)]
                    if possible:
                        expert = max(possible, key=lambda e: (choices[e], -e))
                        node = plan.add("P", span(target, expert), (core_begin,))
                        entries.append((expert, node))
                        outstanding += 1
            computation = sum(selected.values()) * cfg.exp
            before = operator(layer, "routed_experts", (core_begin,), step,
                              flops=computation, traffic=4 * cfg.h * sum(selected.values()))
            before = operator(layer, "comm", (before,), step)
            if new and case.route == "direct":
                # A direct miss feeds the consumer first. Only newly retained weights
                # are copied into HBM, so direct cannot claim free cache fills.
                copy = plan.add("B", (0, len(new) * cfg.exp), (core_begin,))
                before = combine((before, copy))
            discard = sorted(set(misses) | {e for e, _ in supplied})
            if discard:
                done = tuple(node for _, node in supplied)
                before = plan.spans("D", [span(index, e) for e in discard], (before, *done))
            trace.append(dict(step=step, layer=layer, route_ready=gate, start=core_begin,
                              remote=remote, hits=len(hits), misses=len(misses),
                              prefetch=supplied, selected_misses=misses, selected_count=len(selected)))
        before = operator(cfg.layers + 1, "lm_head", (before,), step)
        assert not any(planned.values())
        step_jobs.append((start, before))
        previous = before
    return plan, step_jobs, trace, operators


def evaluate(case, bank, folder, *, smoke=False, count=20):
    width = (CONTEXT if case.phase == "prefill" else 1) * case.batch
    cfg = Deployment(MODELS, PROFILES[case.profile][0], case.mode, case.phase, case.batch, case.tp)
    row = dict(case=case.name, **cfg.layout(), route=case.route, profile=case.profile,
               zipf_alpha=PROFILES[case.profile][1], cache=case.cache, prefetch=case.prefetch,
               startup=case.startup, max_kib=case.max_kib, rx_prime=case.prime,
               rank=case.rank, source="analytical", device_source="sim", context=CONTEXT,
               sla_ms=50 if case.phase == "decode" else 1000,
               status="capacity_exceeded", sla_pass=False)
    if not cfg.fits:
        return row, [], []
    if smoke:
        # Same production path and original expert size. Only the model depth is truncated.
        cfg.layers = cfg.ml = 2
        cfg.dense = 0
    if bank.shape[2] < width or bank.shape[0] < count + 4:
        raise ValueError("The route archive cannot cover the requested batch or sample count")
    data = bank[:count+4, :cfg.ml, :width]
    warm = routes_for_rank(data[:4], case.tp, case.rank)
    groups = routes_for_rank(data[4:], case.tp, case.rank)
    plan, step_jobs, trace, operators = make_plan(case, cfg, groups, warm)
    jobs, counters, execution = plan.run(folder)
    samples = [(jobs[end]["ready_fs"] - jobs[start]["ready_fs"]) / FS_PER_MS for start, end in step_jobs]
    rows = []
    per_step_wait = np.zeros(len(samples))
    for group in trace:
        remote = group["remote"]
        wait = (jobs[group["start"]]["ready_fs"] - jobs[group["route_ready"]]["ready_fs"]) / FS_PER_MS
        per_step_wait[group["step"]] += wait
        remote_ms = jobs[remote]["wait_after_overlap_fs"] / FS_PER_MS if remote is not None else 0
        useful_predictions = [(expert, job) for expert, job in group["prefetch"]
                              if expert in group["selected_misses"]]
        lead = [(jobs[remote]["start_fs"] - jobs[job]["ready_fs"]) / FS_PER_MS
                for _, job in useful_predictions]
        rows.append({**group, "hbf_exposed_ms": wait, "remote_ms": remote_ms,
                     "prefetch_count": len(group["prefetch"]), "predicted_hits": len(lead),
                     "prefetch_ready": sum(x >= 0 for x in lead),
                     "prefetch_ready_lead_ms": sum(max(0, x) for x in lead)})
    write_csv(folder / "expert_groups.csv", rows)
    op_rows = []
    for step, layer, op, start, end, compute, bytes_, comm in operators:
        stop = jobs[end]["ready_fs"]
        wall = (stop - jobs[start]["ready_fs"]) / FS_PER_MS
        op_rows.append(dict(case=case.name, source="analytical", step=step, layer=layer, op_name=op,
                            compute_ms=compute, hbm_io_ms=bytes_ / (cfg.bw/1000), hbf_io_ms=0,
                            comm_ms=comm, exposed_wait_ms=0, total_ms=wall,
                            pct_of_step=wall / samples[step] * 100))
    for group in rows:
        step = group["step"]
        contribution = group["hbf_exposed_ms"]
        op_rows.append(dict(case=case.name, source="analytical", step=step, layer=group["layer"],
                            op_name="hbf_exposed_wait", compute_ms=0, hbm_io_ms=0,
                            hbf_io_ms=group["remote_ms"], comm_ms=0, exposed_wait_ms=contribution,
                            total_ms=contribution, pct_of_step=contribution / samples[step] * 100))
    # Remaining startup, cache promotion, scratch cleanup and concurrent hit-read gaps.
    subtotal = np.zeros(len(samples))
    for op in op_rows:
        subtotal[op["step"]] += op["total_ms"]
    for step, duration in enumerate(samples):
        remaining = duration - subtotal[step]
        assert remaining >= -1e-8, (case, step, remaining)
        op_rows.append(dict(case=case.name, source="analytical", step=step, layer=-1, op_name="cache_and_barriers",
                            compute_ms=0, hbm_io_ms=0, hbf_io_ms=0, comm_ms=0, exposed_wait_ms=0,
                            total_ms=max(0, remaining), pct_of_step=max(0, remaining) / duration * 100))
    write_csv(folder / "operator_breakdown.csv", op_rows)
    duration = sum(samples)
    latency = quantiles(samples, "tpot" if case.phase == "decode" else "ttft")
    hbm = sum(counters[key] for key in ("hbm_local_read", "hbm_local_write",
                                       "staged_write_bytes", "staged_read_bytes"))
    total_selected = sum(g["selected_count"] for g in rows)
    total_hit = sum(g["hits"] for g in rows)
    requested = sum(g["misses"] for g in rows) * cfg.exp
    prefetch_count = sum(g["prefetch_count"] for g in rows)
    ready_count = sum(g["prefetch_ready"] for g in rows)
    predict_hits = sum(g["predicted_hits"] for g in rows)
    if not prefetch_count:
        assert counters["hbf_bytes"] == requested, (case, counters["hbf_bytes"], requested)
    limit = row["sla_ms"]
    hbm_bw = hbm / duration / 1e6
    hbf_bw = counters["hbf_bytes"] / duration / 1e6
    compute_total = sum(op["compute_ms"] for op in op_rows)
    row.update(**latency, **counters, status="completed", samples=len(samples),
               sla_pass=next(value for key, value in latency.items() if "p95" in key) <= limit,
               mean_ms=statistics.mean(samples), rps=case.batch * len(samples) * 1000 / duration,
               total_tps=width * len(samples) * 1000 / duration,
               tps_per_gpu=width * len(samples) * 1000 / duration / cfg.n,
               hbf_exposed_ms=float(per_step_wait.mean()), hbf_exposed_ratio=float(sum(per_step_wait) / duration),
               hbf_avg_gbps=hbf_bw, hbm_avg_gbps=hbm_bw, hbm_bw_util=hbm_bw / (cfg.bw / 1e9),
               hbm_cap_util=cfg.alloc / cfg.cap, hbf_bw_util=hbf_bw / HBF_RATED,
               hbf_busy_ratio=counters["sdk_active_fs"] / (duration * FS_PER_MS),
               hbf_read_amp=counters["hbf_bytes"] / requested if requested else None,
               lhb_bw_util=(counters["lhb_read_bytes"]+counters["lhb_write_bytes"]) / duration / 1e6 / 512,
               gpu_util_time=compute_total / duration, gpu_util_flops=compute_total / duration * COMPUTE_EFF,
               expert_cache_hit_ratio=total_hit / total_selected if total_selected else None,
               prefetch_experts=prefetch_count, prefetch_matching_experts=predict_hits,
               prefetch_ready_experts=ready_count,
               prefetch_ready_mean_lead_ms=sum(g["prefetch_ready_lead_ms"] for g in rows) / ready_count
               if ready_count else None,
               sim_only_s=execution["sim_only_s"], total_wall_s=execution["total_wall_s"],
               peak_rss_mb=execution["peak_rss_mb"])
    for label in ("hbm_bw_util", "hbm_cap_util", "hbf_bw_util", "hbf_busy_ratio", "lhb_bw_util",
                  "gpu_util_time", "gpu_util_flops"):
        assert 0 <= row[label] <= 1 + 1e-8, (case, label, row[label])
    for step, value in enumerate(samples):
        assert abs(sum(op["total_ms"] for op in op_rows if op["step"] == step) / value - 1) < 0.01
    write_json(folder / "metrics.json", row)
    print(f"{case.name} source=analytical device=sim p95_ms="
          f"{next(value for key, value in latency.items() if 'p95' in key):.6f}"
          f" tps={row['total_tps']:.6f} cache_hit={row['expert_cache_hit_ratio']:.6f}"
          f" prefetch_matched={predict_hits}/{prefetch_count} prefetch_ready={ready_count}"
          f" wait_ratio={row['hbf_exposed_ratio']:.6f}", flush=True)
    return row, op_rows, samples


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="zipf12")
    parser.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--mode", choices=("pure_hbm", "hbm_plus_hbf", "hbm_replace_hbf"), default="hbm_replace_hbf")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--route", choices=("staged", "direct", "hbm"), default="staged")
    parser.add_argument("--cache", choices=("per-layer", "global", "oracle"), default="per-layer")
    parser.add_argument("--prefetch", choices=("none", "intra", "k1", "k2", "k4", "oracle"), default="intra")
    parser.add_argument("--startup", choices=("cold", "warm"), default="warm")
    parser.add_argument("--max-kib", choices=(4, 128), type=int, default=128)
    parser.add_argument("--no-prime", action="store_true")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.rank < args.tp or args.batch < 1 or args.samples < 1:
        parser.error("Invalid replay dimensions")
    case = Case(args.profile, args.phase, args.batch, args.mode, args.tp, args.route, args.cache,
                args.prefetch, args.startup, args.max_kib, not args.no_prime, args.rank)
    bank = np.load(args.archive / f"{case.profile}-{case.phase}.npy", mmap_mode="r")
    evaluate(case, bank, args.out, smoke=args.smoke, count=args.samples)
