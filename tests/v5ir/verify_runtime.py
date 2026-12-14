"""Integration checks for the v5 worker. Use with PYTHONPATH set to repo root."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from v5ir.compact import spans
from v5ir.runtime import GPU, compile_plan, run, runs, sha


def check(condition, *message):
    if not condition:
        raise AssertionError(message)


def save(path, rows):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def verify(path):
    """Reconstruct plan independently of the worker. Check all logged edges."""
    manifest = json.loads((path/"run.json").read_text())
    plan = Path(manifest["plan"])
    check(sha(plan)==manifest["plan_sha256"] and sha(path/"plan.txt")==manifest["input_sha256"],
          path, "source mismatch")
    tiles, route = manifest["tiles"], manifest["route"]
    graph, buffers, events, shifts = compile_plan(json.loads(plan.read_text()), route, tiles)
    resources = graph.plan["kernel"]["resources"]
    depth = resources["grid"][2]
    nlog = min(tiles, manifest["logged"])
    slots = manifest["slots_per_sm"]
    scale = dict(flops=0, adds=0, read_B=0, write_B=0)
    fields = dict(MATMUL="flops", ELEMENTWISE="adds", LOAD="read_B", STORE="write_B")
    for e in events:
        scale[fields[e.kind]] += (e.nbytes or e.work)*tiles
        if e.tensor:
            compressed = [(base+i*step, length) for base,length,count,step in runs(e)
                          for i in range(count)]
            check(list(spans(e))==compressed, path, e.id, "compressed byte ranges")
    # The far corner checks non-zero translations and row order against the
    # original uncompressed plan, before service, using a different evaluator.
    tile = tiles-1
    ref = graph.reference(graph.rebind(dict(kernel=graph.plan["kernel"]["name"],**resources), buffers),
                          (tile%graph.gx, tile//graph.gx))
    check(len(ref)==len(events), path, "reference length")
    for e, raw in zip(events, ref):
        check(e.kind==raw.kind and e.deps==raw.deps and e.work==raw.work, path, "translated operation")
        if e.tensor:
            shift = shifts[tile]["ABC".index(e.tensor)]
            check((e.addresses + shift == raw.addresses).all(), path, "translated address", e.id)

    with (path/"summary.csv").open() as src:
        summaries = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(src)]
    check(manifest["repeats"]==len(summaries),path,"repeat count")
    # Reindex by event id, since completion order is data-dependent.
    trace = {}
    with (path/"events.csv").open() as src:
        for r in csv.DictReader(src):
            key = int(r["pass"]),int(r["tile"]),int(r["event"])
            check(key not in trace and key[0]<len(summaries) and key[1]<nlog, path, key)
            trace[key] = tuple(int(r[k]) for k in
                               ("ready_fs","enqueue_or_service_fs","done_fs","sm","z"))
            e = events[key[2]]
            expected = 0
            if e.tensor:
                expected = next(spans(e))[0] + shifts[key[1]]["ABC".index(e.tensor)]
            check((r["kind"],r["tensor"],int(r["version"]),int(r["first_address"]),int(r["bytes"]),int(r["work"]))
                  == (e.kind,e.tensor or "-",e.buffer.version if e.tensor else 0,expected,e.nbytes,e.work),
                  path,"event identity",key)

    rows = []
    for k, s in enumerate(summaries):
        check(s["tiles"]==tiles and s["ctas"]==tiles*depth and s["events"]==tiles*len(events)
              and s["pass"]==k and s["drained_fs"]==s["elapsed_fs"],path,"completion")
        check(all(s[metric]==value for metric,value in scale.items()),path,"work conservation")
        check(s["read_B"]==s["hit_B"]+s["merged_B"]+s["miss_B"]==s["gpu_return_B"]==32*s["l2_sectors"]
              and s["l2_new_hbm_sectors"]*32==s["hbm_read_B"]
              and s["miss_B"]==s["hbm_read_B"]+s["replica_read_B"]+s["lhb_read_B"]
              and s["write_B"]==s["hbm_write_B"],path,"address accounting")
        check(s["hbf_submitted"]*4096==s["hbf_read_B"]==s["replica_write_B"]+s["lhb_write_B"]
              and (route=="direct" or not (s["lhb_write_B"] or s["lhb_read_B"]))
              and (route=="staged" or not (s["replica_write_B"] or s["replica_read_B"])),path,"route")
        occupancy, ports = defaultdict(list), defaultdict(list)
        checked = prior_reads = independent = 0
        for t in range(nlog):
            window = {}
            publish = defaultdict(int)
            for e in events:
                key=k,t,e.id
                ready,begin,done,sm,z = trace[key]
                check(0<=ready<=begin<=done<=s["elapsed_fs"] and sm<manifest["gpu"]["sms"]
                      and z==(e.iteration[0] if depth>1 else 0),path,key,"CTA or time")
                for dep in e.deps:
                    check(trace[k,t,dep][2]<=ready,path,key,"early issue",dep)
                    checked+=1
                if e.kind=="STORE":
                    publish[z]=max(publish[z],done)
                if z and e.kind=="LOAD":
                    if e.tensor=="C":
                        check(publish[z-1] and ready>=publish[z-1] and e.buffer.version==z,path,key,"prior C")
                        prior_reads+=1
                    elif ready<publish[z-1]:
                        independent+=1
                if e.kind in ("MATMUL","ELEMENTWISE"):
                    ports[sm,e.kind].append((begin,done))
                if z not in window:
                    window[z]=[sm,ready,done]
                w=window[z]
                check(sm==w[0],path,key,"CTA moved between SMs")
                w[1],w[2]=min(w[1],ready),max(w[2],done)
            for sm,begin,end in window.values():
                occupancy[sm].extend([(begin,1),(end,-1)])
        for intervals in ports.values():
            intervals.sort()
            check(all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])),path,"SM service overlap")
        peak = 0
        for times in occupancy.values():
            live = 0
            for when,change in sorted(times):
                live += change
                peak = max(peak,live)
            check(live==0 and peak<=slots,path,"resident slots")
        if nlog==tiles:
            check(max(when for times in occupancy.values() for when,change in times)==s["elapsed_fs"],
                  path,"final retirement")
        first = next(e.id for e in events if e.kind=="MATMUL")
        later = next(e.id for e in events if e.kind=="LOAD" and e.tensor=="B" and e.deps)
        rows.append(dict(case=path.name,shape="x".join(map(str,graph.shape)),route=route,**s,
                         trace_events=nlog*len(events),checked_edges=checked,prior_reads=prior_reads,
                         early_AB=independent,peak_logged_per_sm=peak,
                         first_matmul_fs=trace[k,0,first][1],later_B_id=later,
                         later_B_enqueue_fs=trace[k,0,later][1],
                         worker_s=round(manifest["worker_seconds"],4)))
    return rows


def matrix(release):
    base = release/"rebuilt"
    out = base/"decode-out.json"
    split = base/"split-k-out.json"
    cases = [
        ("smoke",out,dict(tiles=2,repeats=2)),
        ("direct",out,dict(tiles=2,route="direct")),
        ("staged",out,dict(tiles=2,route="staged")),
        ("split",split,dict(tiles=2)),
        ("slow-hbm",out,dict(tiles=2,hbm_gbps=64)),
        ("slow-sm",out,dict(tiles=2,gpu=GPU(tensor_flops=512))),
        ("narrow",out,dict(tiles=2,gpu=GPU(stream_credits=1))),
        ("serial",split,dict(tiles=2,logged=2,gpu=GPU(sms=1))),
        ("grid-qkv",base/"gemm-ir-qkv512.json",dict(logged=3)),
        ("grid-split",split,dict(logged=64))]
    for route in ("local","direct","staged"):
        cases.append(("grid-"+route,out,dict(route=route,logged=64)))
        cases.append(("gate-"+route,base/"split-k-gate.json",dict(route=route,logged=192,capacity=192<<20)))
    for name, options in [("repeat", {}), ("credits8", dict(device_credits=8)),
                          ("credits128", dict(device_credits=128)), ("half-link", dict(link_gbps=763.9))]:
        cases.append((name, out, dict(route="direct",logged=64,**options)))
    for name,rx in (("staged128",128<<10),("staged128-rx",512<<10)):
        cases.append((name,out,dict(route="staged",logged=64,device_credits=128,rx_bytes=rx)))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release",type=Path)
    ap.add_argument("root",type=Path)
    ap.add_argument("--part",choices=("prefix","matrix","all"),default="all")
    ap.add_argument("--verify-only",action="store_true")
    args = ap.parse_args()
    root, release = args.root.resolve(), args.release.resolve()
    worker = root/"build/hbf_v5_replay"
    if args.part!="matrix":
        rows=[]
        files = sorted((release/"rebuilt").glob("*.json"))+sorted(release.glob("*/*/plan.json"))
        check(len(files)==34,"incomplete release inputs")
        for f in files:
            name = f.stem if f.stem!="plan" else f.parent.name
            dest=root/"prefix"/name
            if not args.verify_only:
                run(f,worker,dest,tiles=1)
            rows.extend(verify(dest))
            print("prefix",name,rows[-1]["events"],flush=True)
        save(root/"prefix.csv",rows)
    if args.part!="prefix":
        rows=[]
        for name,plan,kw in matrix(release):
            dest=root/name
            if not args.verify_only:
                run(plan,worker,dest,**kw)
            m=json.loads((dest/"run.json").read_text())
            check(sha(worker)==m["worker_sha256"] and plan==Path(m["plan"]) and
                  m["gpu"]==vars(kw.get("gpu",GPU())) and m["route"]==kw.get("route","local") and
                  m["hardware"]["hbm"]["bandwidth_GBs"]==kw.get("hbm_gbps",1766) and
                  m["hardware"]["hybrid"]["device_credits"]==kw.get("device_credits",32) and
                  m["hardware"]["hybrid"]["rx_capacity_B"]==kw.get("rx_bytes",128<<10) and
                  m["hardware"]["hybrid"]["hbf_return"]["gbps"]==kw.get("link_gbps",1527.8) and
                  m["tiles"]==kw.get("tiles",m["grid"][0]*m["grid"][1]) and
                  m["logged"]==kw.get("logged",1) and m["capacity_B"]==kw.get("capacity",32<<20),
                  name,"wrong run profile")
            rows.extend(verify(dest))
            print("matrix",name,rows[-1]["checked_edges"],flush=True)
        cases={(r["case"],r["pass"]):r for r in rows}
        cold,hot=cases["smoke",0],cases["smoke",1]
        check(cold["merged_B"]==8192 and hot["hit_B"]==hot["read_B"] and hot["hbm_read_B"]==0,
              "cold sharing and hot reuse")
        for name in ("direct","staged","narrow","slow-hbm"):
            r=cases[name,0]
            check(r["first_matmul_fs"]>cold["first_matmul_fs"] and
                  r["later_B_enqueue_fs"]>cold["later_B_enqueue_fs"],name,"feedback")
        check(cases["slow-sm",0]["elapsed_fs"]>cold["elapsed_fs"] and
              cases["serial",0]["elapsed_fs"]>cases["split",0]["elapsed_fs"] and
              cases["split",0]["early_AB"]>0,"compute or partition ordering")
        for group,weight in (("grid-",32<<20),("gate-",192<<20)):
            local=cases[group+"local",0]
            for r in (cases[group+"direct",0],cases[group+"staged",0]):
                check(all(r[key]==local[key] for key in ("ctas","events","flops","adds","read_B","write_B"))
                      and r["hbf_read_B"]==weight,group,"route comparison")
        for f in ("events.csv","summary.csv","plan.txt"):
            check(sha(root/"repeat"/f)==sha(root/"grid-direct"/f),f,"non-deterministic direct run")
        baseline = cases["grid-direct",0]
        for name in ("credits8","credits128","half-link","staged128","staged128-rx"):
            check(all(cases[name,0][k]==baseline[k] for k in
                      ("read_B","write_B","events","flops","adds","hbf_read_B","hbf_submitted")),
                  "control changed workload",name)
        check(cases["credits8",0]["elapsed_fs"] > baseline["elapsed_fs"] >
              cases["credits128",0]["elapsed_fs"],"SDK window unresponsive")
        check(cases["staged128-rx",0]["elapsed_fs"] < cases["staged128",0]["elapsed_fs"],
              "staged RX unresponsive")
        save(root/"matrix.csv",rows)


if __name__=="__main__":
    main()
