"""Assemble a review package from a verified test-yiheng experiment directory."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

from common import ROOT, digest, read_csv, write_csv, write_json

BASE = "ba98c2b65f5ce0fc06114c1dc5c061594ede98a1"
FIX = "adbd25bfae91403beb39697d7235a791d8a08dc1"
LABELS = {"pure_hbm": "纯 HBM", "hbm_replace_hbf": "半宽替换", "hbm_plus_hbf": "全宽加装",
          "hbm": "HBM", "direct": "直供", "staged": "HBM 中转", "ssd": "PCIe SSD", "ddr": "DDR"}
NAMES = ["00_README_INDEX.md", "01_EXPERIMENT_REPORT.md", "02_manifest.json", "03_summary.json",
         "04_test_yiheng.patch", "05_phase0_integration_plan.md", "06_raw_proof.log",
         "07_moe_main_results.csv", "08_moe_ablation_and_diff.csv", "09_other_scenarios.csv"]
NATIVE_ROWS = (
    "zipf12.decode.37.pure_hbm.1.hbm.per-layer.intra.warm.128.True.0",
    "zipf12.decode.39.hbm_plus_hbf.1.staged.per-layer.intra.warm.128.True.0",
    "zipf12.decode.39.hbm_plus_hbf.1.direct.per-layer.intra.warm.128.True.0",
    "zipf12.decode.28.hbm_replace_hbf.2.staged.per-layer.intra.warm.128.True.0",
    "grouped.prefill.1.pure_hbm.8.hbm.per-layer.intra.warm.128.True.0",
    "grouped.prefill.1.hbm_plus_hbf.4.staged.per-layer.intra.warm.128.True.0",
)


def git(*args):
    return subprocess.check_output(("git", *args), cwd=ROOT, text=True)


def load(path):
    return json.loads(path.read_text())


def select(rows, **criteria):
    return [r for r in rows if all(r.get(k) == str(v) for k,v in criteria.items())]


def num(value, digits=2):
    return f"{float(value):,.{digits}f}" if value not in (None, "") else "—"


def pct(value):
    return f"{100*float(value):.1f}%" if value not in (None, "") else "—"


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join((line(headers), line(["---"]*len(headers)), *(line(row) for row in rows)))


def name(row):
    return " ".join((row["profile"], row["phase"], "B"+row["batch"],
                     LABELS[row["hardware"]], LABELS[row["route"]]))


def render(tables, manifest):
    frontier = tables["frontier"]
    official = ("pure_hbm", "hbm_plus_hbf", "hbm_replace_hbf")
    ds = select(frontier, profile="grouped", phase="prefill", batch=1)
    pick = {hw: min(select(ds, hardware=hw, sla_pass=True), key=lambda r: (
        int(r["gpu_count"]), -float(r["total_tps"]))) for hw in official}
    fine = {(p,hw): max(select(frontier, profile=p, phase="decode", hardware=hw, gpu_count=1,
                              sla_pass=True), key=lambda r: (int(r["batch"]),float(r["total_tps"])))
            for p in ("zipf12","zipf06") for hw in official}
    native = {r["case"]: r for r in tables["native"]}
    typical = [native[k] for k in NATIVE_ROWS]
    p, a = pick["pure_hbm"], pick["hbm_plus_hbf"]
    report = ["# MoE 权重分层与 KV 读回放", "",
              f"**DeepSeek-V2 4K Prefill 估算省 {int(p['gpu_count'])-int(a['gpu_count'])} 张卡。** "
              f"全宽加装从 {p['gpu_count']} 减到 {a['gpu_count']} 张卡，"
              f"总吞吐从 {num(p['total_tps'],0)} 降至 {num(a['total_tps'],0)} 输入 tokens/s。"
              f"Qwen3-30B 同卡 Decode 的最大达标 Batch，α=1.2 时从 {fine['zipf12','pure_hbm']['batch']} "
              f"升至 {fine['zipf12','hbm_plus_hbf']['batch']}，"
              f"α=0.6 时升至 {fine['zipf06','hbm_plus_hbf']['batch']}。", "",
              "SDK 请求、设备字节和链路就绪时间是 sim。加入估算的 GPU 算力和通信后，"
              "TPOT、TTFT、吞吐以及缩卡边界为 analytical。MoE 使用 4K 上下文和固定路由。"
              "实跑逐卡记录，卡数扫描按每层最慢的 rank 汇总。少于 20 个样本的点只用于方向检查。"
              " [主实验数据](07_moe_main_results.csv)", "",
              "## 扩并发与缩卡", "",
              table(("路由", "硬件", "路径", "最大达标 Batch", "吞吐 tokens/s", "TPOT P95 ms"),
                    [(p,LABELS[hw],LABELS[r["route"]],r["batch"],num(r["total_tps"]),num(r["tpot_p95_ms"]))
                     for (p,hw),r in fine.items()]), "",
              table(("负载", "卡数", "硬件", "路径", "P95 ms", "集群吞吐 tokens/s", "达标"),
                    [(r["phase"],r["gpu_count"],LABELS[r["hardware"]],LABELS[r["route"]],
                      num(r.get("ttft_p95_ms") or r.get("tpot_p95_ms")),num(r.get("total_tps")),
                      "是" if r["sla_pass"]=="True" else "否") for r in ds+
                     select(frontier,profile="grouped",phase="decode",batch=16)
                     if r["gpu_count"] in ("2","4","8","16") and r["route"] in ("hbm","staged")]), "",
              "## 完整模型回放", "",
              table(("工况", "卡数／样本数", "P50 / P95 / P99 ms", "每秒请求",
                     "每秒 token", "等待 HBF 占比"),
                    [(name(r),r["gpu_count"]+" / "+r["samples"],
                      " / ".join(num(r[("tpot" if r["phase"]=="decode" else "ttft")+f"_p{q}_ms"])
                                 for q in (50,95,99)),num(r["rps"]),num(r["total_tps"]),
                      pct(r["hbf_exposed_ratio"])) for r in typical]), "",
              table(("工况", "GPU 计算占比", "GPU 算力利用率", "HBM 带宽利用率", "HBM 容量占用",
                     "HBF 带宽利用率", "HBF 忙时占比", "读放大"),
                    [(name(r),*(pct(r[k]) for k in ("gpu_util_time","gpu_util_flops","hbm_bw_util",
                      "hbm_cap_util","hbf_bw_util","hbf_busy_ratio")),num(r["hbf_read_amp"])) for r in typical]),
              "",
              "全宽和半宽使用 1,766 和 883 GB/s 的 HBM 口。直供经 512 GB/s 的 LHB 口，"
              "读写均占用同一端口。中转需要在 HBM 写入再读出。直供需留作缓存的专家额外写入 HBM。"
              "等待 HBF 统计在共享专家及本地专家供数之后仍未隐藏的等待。", "",
              "## 缓存与预取", "",
              table(("工况","缓存算法","预取","初始缓存","TPOT P95 ms","吞吐 tokens/s","缓存命中",
                     "预测命中／预取","按时命中","平均提前 ms","等待 HBF 占比"),
                    [(name(r),r["cache"],r["prefetch"],r["startup"],num(r["tpot_p95_ms"]),
                      num(r["total_tps"]),pct(r["expert_cache_hit_ratio"]),
                      r["prefetch_matching_experts"]+" / "+r["prefetch_experts"],r["prefetch_ready_experts"],
                      num(r["prefetch_ready_mean_lead_ms"],3),pct(r["hbf_exposed_ratio"]))
                     for r in tables["policy"]+tables["boundary"]+tables["native_frontier"]
                     if r.get("status")=="completed"]), "",
              "缓存对照保留相同的槽数。Oracle 可看本轮实际路由，只用于上界参照。所有预测的设备流量都计入。"
              "插值扫描沿用原来的 HBM 有效带宽折扣，逐请求回放在物理端口上排队。两种结果分列。"
              "策略表的最大达标并发仅限已跑点。", "",
              "## 4 KiB 和 128 KiB 读合并", "",
              table(("工况","上限 KiB","冷启动提早返回","SDK 4 KiB 次数","SDK 128 KiB 次数",
                     "TPOT P95 ms","等待 HBF ms","吞吐 tokens/s"),
                    [(name(r),r["max_kib"],"开" if r["rx_prime"]=="True" else "关",r["sdk_4kib"],
                      r["sdk_128kib"],num(r["tpot_p95_ms"]),num(r["hbf_exposed_ms"]),num(r["total_tps"]))
                     for r in tables["ablation"] if r.get("status")=="completed"]), "",
              "历史捕获路由按相同地址、放置和顺序复跑。保留旧端口的行观察后端差异，切换新端口的行"
              "同时体现粒度、在途额度与回传模型的变化。MoE v2 的大模型结果从 SDK 读耗时插值。"
              "本轮把插值计算和逐请求回放分列。 [消融与旧数据](08_moe_ablation_and_diff.csv)", "",
              "## 迁入的 KV 场景", ""]
    kv = tables["kv"]
    section = [("共享前缀", LABELS[r["tier"]], "首轮 KV 就绪", num(r["old_cold_supply_ms"],3),
                num(r["cold_supply_ms"],3), f"第二轮 {num(r['second_supply_ms'],3)} ms")
               for r in select(kv, scenario="shared-prefix-kv", prefix_sharing="shared", setup="full")]
    section += [("会话恢复 4×",LABELS[r["tier"]],"冷回载 P95",num(r["old_reload_p95_ms"],3),
                 num(r["reload_p95_ms"],3),f"P50 {num(r['reload_p50_ms'],3)} ms，"
                 f"有效带宽 {num(r['effective_read_gbps'])} GB/s")
                for r in select(kv, scenario="session-kv-cache", overcommit=4, setup="full")]
    section += [("块稀疏 1 KiB / 15%",LABELS[r["tier"]],"TPOT P95",num(r["old_tpot_p95_ms"],3),
                 num(r["tpot_p95_ms"],3),f"读放大 {num(r['read_amp'],3)} 倍")
                for r in select(kv, scenario="block-sparse-kv-cache", block_bytes=1024,
                                access_percent=15, locality="uniform", layout="packed", setup="full")]
    report += [table(("场景","路径","指标","旧时延 ms","新时延 ms","补充"),section), "",
               "共享前缀输入为 1,536 token 和 36 层，原始档案只含 KV 就绪时间。会话恢复使用 8 MiB 会话、"
               "4 个 HBM 槽和 48 次纯读。块稀疏使用 32 MiB 上下文和 16 步。4 KiB 隔页微基准的新旧请求"
               "数和物理字节相同。归档工作负载包含重复命中，就绪顺序改变时，缓存中的额外命中也会改变设备流量。"
               "在线 SGLang 调度钩子、真实权重和 GPU 集群未接入。"
               " [全部 KV 数据和标定](09_other_scenarios.csv)", "",
               "## 实验耗时与复跑", "",
               table(("阶段","配置数","实际用时 秒","最大内存 MiB"),
                     [(r["phase"],r["configs"],num(r["actual_s"]),num(r["max_mb"]))
                      for r in manifest["phase_times"]]), "",
               f"{manifest['native_pairs']} 组 MoE 逐请求配置通过独立进程 SHA-256 对照。"
               f"共归档 {len(manifest['runs'])} 次进程的命令、退出码和实际用时。"
               "计时和内存按每次实际执行单列。 [运行清单](02_manifest.json) · [原始证明](06_raw_proof.log)", "",
               "最小复现命令需要先构建场景 worker。", "",
               "    bash build.sh --scenario",
               '    OPENBLAS_NUM_THREADS=1 python3 -B scenarios/check_integration.py --archive "$ROUTE_ARCHIVE" --out results/moe-smoke-new',
               "",
               f"远端状态 {manifest['push']['status']}，提交 {manifest['test_yiheng_head']}。"
               " [提交补丁](04_test_yiheng.patch) · [融合方案](05_phase0_integration_plan.md)", ""]
    return "\n".join(report)


def make(out):
    phases = {"native":"m1-direct-replay","frontier":"m1-frontiers","policy":"m2-policies",
              "boundary":"m2-boundary","native_frontier":"m2-native-frontier",
              "ablation":"m3-ablation","legacy_moe":"m3-legacy-routes",
              "kv":"s2","profiles":"m3-burst-profiles"}
    tables = {key: read_csv(out/phase/"summary.csv") for key,phase in phases.items()}
    calibration = read_csv(out/"phase1-verified/calibration.csv")
    push = load(out/"push.json")
    assert push["local"] == git("rev-parse","HEAD").strip()
    assert push["status"] == "PUSHED" or (out/"test-yiheng.bundle").is_file()
    env = load(out/"environment.json")
    records=[]
    checked = (*phases.values(),"phase1-verified","phase1-stream-build","phase1-moe-stream",
               "integration-check","frontier-audit")
    for path in sorted(out.rglob("record.json")):
        relative=path.relative_to(out)
        record=load(path)
        if relative.parts[0] in checked:
            assert record["exit_code"] == 0, path
        records.append({"record":str(relative),**record})
    times=[]
    for phase in phases.values():
        timing=load(out/phase/"time.json")
        rss=[r["peak_rss_mb"] for r in records if r["record"].startswith(phase+"/") and
             r["peak_rss_mb"] is not None]
        times.append(dict(phase=phase,configs=timing.get("n_configs",timing.get("configs")),
                          actual_s=timing["total_actual_s"],max_mb=max(rss) if rss else None))
    moerows=[{"experiment":key,**r} for key in ("native","frontier","policy","boundary","native_frontier")
             for r in tables[key]]
    pairs=sum(bool(r.get("repeat_files")) for key in ("native","policy","boundary","native_frontier","ablation")
              for r in tables[key])
    manifest=dict(dev_base=BASE, read_fix_commit=FIX, test_yiheng_head=push["local"], push=push,
                  environment=env, phase_times=times, native_pairs=pairs, runs=records,
                  input_sha256=env["input_sha256"])
    report=render(tables,manifest)
    (out/"REPORT.md").write_text(re.sub(r"\]\((0[0-9]_[^)]+)\)", r"](handoff_for_review/\1)", report))
    write_csv(out/"summary.csv",moerows)
    write_csv(out/"operator_breakdown.csv",(r for key in NATIVE_ROWS for r in read_csv(
        out/"m1-direct-replay"/key/"run-1/worker/operator_breakdown.csv")))
    lift=out/"handoff_for_review"
    lift.mkdir()
    (lift/NAMES[1]).write_text(report)
    write_json(lift/NAMES[2],manifest)
    write_json(lift/NAMES[3],dict(dev_base=BASE,test_yiheng_head=push["local"],calibration=calibration,**tables))
    (lift/NAMES[4]).write_text(git("diff","--binary",BASE+"..HEAD"))
    shutil.copy2(out/"phase0_integration_plan.md",lift/NAMES[5])
    shutil.copy2(out/"summary.csv",lift/NAMES[7])
    write_csv(lift/NAMES[8],[{"experiment":key,**r} for key in ("ablation","legacy_moe") for r in tables[key]])
    write_csv(lift/NAMES[9],[*({"experiment":"kv",**r} for r in tables["kv"]),
                            *({"experiment":"calibration",**r} for r in calibration)])
    proof=[(out/"git_proof.log").read_text(),(out/"phase1-verified/unit_summary.txt").read_text()]
    for path in sorted((out/"phase1-verified/calibration").glob("prepare-128-64-*/stdout.log")):
        proof.append(path.read_text())
    raw_case=out/"m1-direct-replay"/NATIVE_ROWS[1]
    proof.extend((raw_case/run/"stdout.log").read_text() for run in ("run-1","run-2"))
    proof.extend([(raw_case/"run-1/worker/stdout.log").read_text(),(raw_case/"sha256.txt").read_text()])
    lines=git("diff","--no-color",BASE+"..HEAD","--","scenarios/device_replay.cpp").splitlines()
    first=next(i for i,s in enumerate(lines) if "void issue_windows()" in s)
    proof.append("\n".join(lines[first:first+39]))
    proof.extend(p.read_text() for p in sorted(out.glob("m*/**/sha256.txt")) if p.parent != raw_case)
    if (out/"frontier-audit/sha256.txt").is_file():
        proof.append((out/"frontier-audit/sha256.txt").read_text())
    raw="\n".join(proof).rstrip()+"\n"

    def index():
        return "# 交付文件\n\n分支 test-yiheng，提交 "+push["local"]+"。\n\n"+table(
            ("文件","字节数","SHA-256"),
            [(f"[{n}]({n})",(lift/n).stat().st_size,digest(lift/n)) for n in NAMES[1:]])+"\n"

    proof_path=lift/NAMES[6]
    proof_path.write_text(raw)
    index_path=lift/NAMES[0]
    index_path.write_text(index())
    for _ in range(5):
        rel=str(lift.relative_to(ROOT))
        listed=subprocess.check_output(["ls","-lh",rel],cwd=ROOT,text=True)
        content=raw+"\n$ ls -lh "+rel+"\n"+listed
        if proof_path.read_text()==content:
            break
        proof_path.write_text(content)
        index_path.write_text(index())
    else:
        raise RuntimeError("Review directory listing did not stabilize")
    for path in lift.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            if not target.startswith(("http://","https://")):
                assert (lift/target.split("#")[0]).is_file(),(path,target)
    assert set(p.name for p in lift.iterdir()) == set(NAMES)
    archive=out/"handoff_for_review.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        tar.add(lift,arcname=lift.name)
    with tarfile.open(archive) as tar:
        for name in NAMES:
            assert tar.extractfile(lift.name+"/"+name).read() == (lift/name).read_bytes()
    (out/"handoff_for_review.sha256").write_text(digest(archive)+"  "+archive.name+"\n")
    print(f"Review package: {archive}  {digest(archive)}",flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    make(parser.parse_args().results.resolve())
