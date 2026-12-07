# MoE 权重分层和 KV 回放

专家和 KV 访问由 `src/memory.cpp` 调度，HBF 访问由 `src/systemc_device.cpp` 交给 SystemC 和 SSN SDK 0.2.0。原有 QKV 回放仍使用 `run_v3.sh`。新增场景可以在 CPU 上运行，不需要模型权重或 A100。

| 文件 | 工作内容 |
| --- | --- |
| `device_replay.cpp`、`replay.py` | 按输入依赖执行请求，记录实际传输、SDK 粒度和时间 |
| `moe.py`、`models/`、`routes.py` | 回放 Qwen3-30B 和 DeepSeek-V2 的逐层专家请求 |
| `native_matrix.py`、`burst_profiles.py` | 独立进程复跑完整模型和专家读带宽点 |
| `frontiers.py` | 用实际 SDK 模拟出的读耗时估算所有卡的容量和 SLA |
| `kv.py`、`archive_moe.py` | 复跑历史的共享前缀、会话恢复、块稀疏、已捕获的 MoE 路由 |
| `regression.py`、`check_integration.py` | 运行原单测、原带宽门槛和新版驱动的最小 MoE 测试 |

## 构建与最小复现

用 C++17、Python 3.10 或以上、NumPy 和 GNU `time`。通过 `HBF_SYSTEMC_ROOT` 指定 SystemC 2.3.4 安装，通过 `HBF_SDK_ROOT` 指定已授权安装的 SSN 0.2.0。SDK 和外部数据不随仓库分发。

```bash
bash build.sh --scenario
bash build.sh --read-probe
export OPENBLAS_NUM_THREADS=1
python3 -B scenarios/routes.py --out results/route-archive
python3 -B scenarios/check_integration.py --archive results/route-archive \
  --out results/minimal-moe
```

`check_integration.py` 用同一份路由分别提交 4 KiB 和 128 KiB，校验物理读字节和缓存命中完全一致，并检查 SDK 交易实际发生了合并。用 `python3 scenarios/moe.py --help` 查看单场景的配置。结果目录包含 `plan.txt`、`jobs.csv`、`counters.csv`、`expert_groups.csv`、`operator_breakdown.csv` 和 `metrics.json`。

```bash
python3 -B scenarios/native_matrix.py --archives results/route-archive \
  --matrix main --out results/moe-main --jobs 8
python3 -B scenarios/native_matrix.py --archives results/route-archive \
  --matrix policy --out results/moe-policy --jobs 8
python3 -B scenarios/native_matrix.py --archives results/route-archive \
  --matrix boundary --out results/moe-boundary --jobs 8
python3 -B scenarios/native_matrix.py --archives results/route-archive \
  --matrix native-frontier --out results/moe-native-frontier --jobs 8
python3 -B scenarios/native_matrix.py --archives results/route-archive \
  --matrix ablation --out results/moe-ablation --jobs 8
python3 -B scenarios/burst_profiles.py --out results/burst-profiles --jobs 8
python3 -B scenarios/frontiers.py --archives results/route-archive \
  --profiles results/burst-profiles/summary.csv --out results/frontiers
```

复跑历史实验需要原 `hbf-6scenarios-validation` 目录，包括每个条件的 `native_plan.txt` 与 `comparison.csv`。路径中的 `build/` 可省略。

```bash
python3 -B scenarios/kv.py --legacy-results "$HBF_LEGACY_RESULTS" --out results/kv --jobs 8
python3 -B scenarios/archive_moe.py --legacy-moe "$HBF_LEGACY_RESULTS/moe-weight-tiering" \
  --out results/legacy-moe --jobs 4
```

重跑原有单测和原带宽标定需主 README 列出的 v3 档案。另设 `HBF_ARCHIVED_CHAIN` 指向历史链目录，`HBF_COSIM_ROOT` 指向原安装，`HBF_WORKSPACE_ROOT` 指向其数据根目录。用下列命令新建验证目录。

```bash
python3 -B scenarios/regression.py --out results/regression \
  --prior-calibration "$HBF_PRIOR_CALIBRATION"
```

## 参数和数据来源

- 纯 HBM、全宽加装、半宽替换分别为 80 GB、80 GB + HBF、40 GB + HBF。HBM 口为 1,766 或 883 GB/s。HBF 使用 SDK 自带的 512 GB、1,536 GB/s 时序，应用设最多 64 个 128 KiB 窗口并发，设备信用仍逐 4 KiB 页归还。底层上限为 4 KiB 或 128 KiB。
- `direct` 经 512 GB/s LHB 端口给 GPU。若软件随后选择保留刚读到的专家，显式计一次 HBM 写入。 `staged` 使用 HBM 副本。当前全速配置由 SDK 模拟 HBF 回传，RX 单端口在两个方向合计 3,072 GB/s，避免把同一 HBF 回传再串一次。
- `k1/k2/k4` 给下一层到第四层提前读专家，总并发预算由策略名给出。直供额外受 32 MiB LHB 容量限制。`oracle` 只作上界对照。设备仍按 4 KiB 页管理信用。
- 设备事件、物理读写字节和 SDK 粒度是 `sim`。GPU 计算和集合通信是解析估算，因此含两者的 TTFT、TPOT、吞吐和跨卡容量结论是 `analytical`。本回放没有在线请求排队。多卡设备回放的每行对应一个 rank，多卡边界表的每个 MoE 层取最慢 rank。
- 档案 KV 回放根据实验需要保留旧 DDR、SSD 与 HBF 端口设置以做前后对照。共享前缀档案只有 KV 就绪时间，在线 TTFT 未由该图覆盖。会话恢复和块稀疏沿用原有计算时长假设。
