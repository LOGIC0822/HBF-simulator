# 原生 v3 的 Prefill 读量和 Decode 时延修正

Qwen3-8B BF16 · 单卡 A100 80 GB PCIe · HBM-only · LongBench SAMSum 2,048 token + 4 步、PassageRetrieval-zh 4,096 token + 2 步

组合配置 `coverage-profile` 跑完两条完整请求。4K 整段 HBM 读量 MAPE **10.44% → 3.01%**，72 次 Decode Gate/Up 时延 MAPE **26.61% → 2.55%**，72 次 Down **17.63% → 2.34%**。4K 前向时延 MAPE **6.35% → 6.54%**，CPU 墙钟 **40 分 14 秒 → 54 分 30 秒**。 [完整前向汇总](results/summary.csv) · [4K 全层算子实测配对](4k-paired-results/operator_summary.csv)

## 实现

| 组 | 变化 |
|---|---|
| `wave-weights` | 本轮的对照配置，Prefill QKV 与输出投影仅 5 层使用详细回放 |
| `coverage` | 36 层 Prefill QKV 走已有逐 CTA 地址回放，36 层输出投影走已有 CTA 波次回放。保留原 Decode QKV 分层设置和 FFN 波次 |
| `read-profile` | 使用与捕获 launch 几何匹配的 A100 异步读校准。默认覆盖 Decode 的 Gate/Up 和 Down，另做三算子对照 |
| `coverage-profile` | 同时启用全层 Prefill 读回放和 Decode 异步读服务率，默认只给 Gate/Up 和 Down 启用 |
| `split-k` | 让同一驻留波次的 K 分片共用供数队列，部分结果的读取继续依赖前一分片的写完成。仅用于单因素对照 |

全层回放保留每一层自己的地址与 L2 状态。例如 4K 第 1、2 层的输出投影虽然 launch 一样，新模拟读量分别约 155.66 和 126.03 MB。2K 和 4K 的常规 Prefill、截短一个 token 的 Prefill 形状，以及原 Decode launch 都通过配置核对。所有实验使用固定 40 MiB L2、两分区、16 路，原 HBM 服务维持 1,766 GB/s，写入路径沿用原实现。 [回放入口](run.py) · [原型源码](src/qkv_replay.cpp)

## A100 的独立异步读校准

64、96 和 384 CTA 在相同读量下的有效供数不同。捕获的 CUTLASS/cuBLAS 权重加载使用 `LDGSTS...LTC128B`，因此另做了按捕获的 Tile、K 步长、分片数和 CTA 驻留量读同样大小张量的异步拷贝对照。各组轮流读取总和大于 L2 容量的缓冲区，CUDA Event 记录 7 个批次的中位值。下表是独立拷贝的有效载荷速率，供数模型随后用真实 LongBench 的算子时间检验。

| 匹配的 Decode 形状 | 关闭 128 B 预取提示（GB/s） | 启用 128 B 预取提示（GB/s） |
|---|---:|---:|
| 输出投影，64 CTA，33.55 MB | 1,411.91 | 1,411.91 |
| Down，64 CTA，100.66 MB | 1,545.05 | 1,545.05 |
| Gate/Up，384 CTA，201.33 MB | 1,281.53 | **1,667.94** |

Gate/Up 的 K 面板每行 64 B，预取提示覆盖相邻的半条 128 B L2 线。测试直接测出了开启提示后的速率变化。v3 用启用提示的实测速率作为该匹配访问模式的有效返回服务参数，HBM 物理带宽仍在原模型中独立计费。该近似不需要改变 HBM 通道、bank 或写回策略。在每个匹配算子退出后恢复原返回服务，代码要求切换点没有未完成的返回请求。 [探针源码](src/async_read.cu) · [128 B 提示对照](a100-prefetch/timings.csv) · [固定速率的旧对照](../v3-hbm-fidelity-20261203/REPORT.md)

## 单因素回放

用 2K LongBench 回放每步第 0 层前缀，用 4K LongBench 回放到每步第 6 层。时延误差使用同一批 A100 NCU 配对样本。两个候选的 Prefill 记录与已归档的原配置一致，配对 GEMM 的 HBM 读量保持逐节点一致。

| Decode 配对 | 原配置 MAPE | 只重叠 Split-K | 异步读服务覆盖三项 | 异步读服务仅用于 Gate/Up 和 Down |
|---|---:|---:|---:|---:|
| 2K QKV、输出投影、Gate/Up、Down 合计 | 17.12% | 17.30% | 8.11% | **7.57%** |
| 2K 输出投影、Gate/Up、Down 合计 | 15.74% | 15.99% | 3.73% | **3.01%** |
| 4K QKV、输出投影、Gate/Up、Down 合计 | 13.69% | 13.87% | 10.67% | **8.65%** |
| 4K 输出投影、Gate/Up、Down 合计 | 14.68% | 14.91% | 10.65% | **7.96%** |

2K 首步 Gate/Up 的 A100 中位值为 **123.84 µs**，原模拟 **158.84 µs**，只重叠 Split-K **159.75 µs**，启用异步读服务 **122.25 µs**。4K 的 Gate/Up 时延 MAPE **22.56% → 5.67%**，Down **11.05% → 7.79%**，输出投影却从 **10.42% 升到 18.51%**。两种长度上的输出投影均保留原供数，三项同时启用的长回放已终止。单独的 Split-K 重排保留为对照。 [配对逐算子数据](prefix-results/operator_breakdown.csv) · [前缀的墙钟和内存](prefix-results/summary.csv) · [中止记录](runs/stopped.csv)

## 4K 第 1–3 层的新增 A100 读量验证

这三层过去都用分组路径，未参与此前配对。本轮用相同 LongBench 词元、相同生成输出和相同 launch，采集 5 次 Nsight Compute 计数。

| Prefill 算子 | 原读量（平均每层） | 全层详细回放后 | A100 平均每层 | 读量 MAPE 前后 | NCU 时延 MAPE 前后 |
|---|---:|---:|---:|---:|---:|
| QKV | 77.18 MB | 234.96 MB | 244.83 MB | **68.48% → 4.05%** | **3.58% → 0.82%** |
| 输出投影 | 65.24 MB | 145.78 MB | 164.60 MB | **60.37% → 11.44%** | **2.89% → 0.21%** |
| KV 写入 | 6.31 MB | 9.10 MB | 14.07 MB | 55.15% → 35.27% | 26.02% → 29.28% |
| V 打包 | 1.88 MB | 2.70 MB | 8.29 MB | 77.36% → 67.35% | 65.96% → 63.66% |
| K 打包 | 0.048 MB | 0.048 MB | 5.43 MB | 99.12% → 99.12% | 70.71% → 70.71% |

该对照通过缓存状态修正了部分后续算子读量。K 打包仍需按自己的发射与缓存驻留逻辑验证。 [逐节点新计数对照](heldout-first/operator_breakdown.csv) · [硬件原始计数](4k-hardware-counters/gpu/final-counter/counters.csv)

## 4K Prefill 仍偏快的来源

另采集同一请求 5 次 Nsight Systems 时间线，与模板逐个核对 1,447 个节点的内核、Grid、Block 和提交顺序。Profiler 内的 Prefill 前向中位值为 **329.58 ms**，其中 kernel 时间约 **327.79 ms**。对照模拟的 kernel 时间为 **298.35 ms**，主机提交等待仅 **0.99 ms**，所以 Prefill 偏快主要在设备执行账本里。按每个 kernel 的实测中位值累加，原模型的 Attention 少算 **12.65 ms**，Gate/Up 少算 **9.63 ms**，Down 少算 **2.65 ms**。只补齐 QKV 和输出投影的 HBM 读量不会补回这两项主要时延差。整请求 MAPE 延用无 profiler 的独立 CUDA Event 参考。 [真实时间线对齐结果](4k-trace-baseline/summary.csv) · [逐算子时间汇总](4k-trace-baseline/operator_summary.csv)

在 4K 第 1 层接入已有的 warp 访存轨迹，模拟 Attention 从 **1.581 → 1.650 ms**，接近 NCU 的 **1.682 ms**。同时 HBM 读量从 **45.98 → 125.01 MB**，实测 **55.98 MB**，读量 MAPE 从 **17.85% 升到 123.38%**。详细路径中 **72.70 MB** 来自线程局部栈的 HBM 缺失。该集成对照保留为负结果，组合配置继续用原先的常驻 CTA Attention。 [第 1 层对照](attention-check/operator_breakdown.csv) · [按张量计费的轨迹结果](runs/attention-4k/4096/attention-trace/model_nodes.csv)

## 完整请求核对

| SAMSum 2K + 4 步 | Prefill 时延 MAPE | Decode 时延 MAPE | 整段时延 MAPE | 模拟 HBM 总读量 | 实际 CPU 墙钟 |
|---|---:|---:|---:|---:|---:|
| 原配置 | 6.93% | 2.12% | 2.68% | 97.84 GB | 1,219.80 s |
| 全层 Prefill 读回放 | 6.90% | 2.12% | 2.66% | 101.66 GB | 1,836.12 s |
| 组合配置 | 6.90% | 2.12% | 2.66% | 101.66 GB | 1,779.29 s |

2K 缺少整段 A100 HBM 计数，比较读量误差时使用逐算子配对。两种新组的纯回放 CPU 用时分别为 **1,833.97 s** 和 **1,777.15 s**，峰值 RSS 为 **299.11 MiB** 和 **297.40 MiB**。逐节点结果保留在 `runs/`，以 GPU 节点时间加提交等待核对前向时间。 [2K 完整请求](full-2k-comparison/summary.csv) · [2K 逐算子](full-2k-comparison/operator_breakdown.csv)

2K 组合配置的 144 次 Decode Gate/Up 时延 MAPE 从 **27.21% → 2.09%**，144 次 Down 从 **18.15% → 1.92%**。两类的计数样本 HBM 读量误差分别维持在 **0.031%** 与 **0.018%**。四步 Decode 的设备时间 **53.06 → 45.85 ms**，按已有的提交时间轴统计，等待下一条提交的空闲时间 **96.15 → 103.36 ms**，前向完成仍为 **149.21 ms**。 [逐类算子统计](full-2k-comparison/operator_summary.csv)

| PassageRetrieval-zh 4K + 2 步 | Prefill 读量 MAPE | 整段读量 MAPE | Prefill 时延 MAPE | Decode 时延 MAPE | 整段时延 MAPE | 实际 CPU 墙钟 |
|---|---:|---:|---:|---:|---:|---:|
| 原配置 | 14.28% | 10.44% | 10.12% | 12.56% | 6.35% | 2,414.25 s |
| 全层 Prefill 读回放 | **4.11%** | **3.01%** | 10.34% | 12.56% | 6.54% | 3,520.56 s |
| 组合配置 | **4.11%** | **3.01%** | 10.34% | 12.56% | 6.54% | 3,269.85 s |

4K Prefill 读量从 **73.026 增至 81.691 GB**，A100 是 **85.190 GB**。增加的 **8.665 GB** 中，QKV 占 **4.891 GB**，输出投影占 **2.358 GB**，QK Norm 和后续 RMSNorm 合计增加 **1.308 GB**。这补回了原整段 Prefill 漏读的约 **71%**。整请求 A100 为 **116.685 GB**，开启全层回放后模拟为 **113.173 GB**。4K 全层组与组合组的模拟引擎用时分别为 **3,517.91 s** 和 **3,267.21 s**，峰值 RSS 分别为 **408.18 MiB** 和 **407.43 MiB**。 [4K 逐步和整段结果](results/summary.csv)

采用新采的 4K 全层时间线，组合组的 72 次 Decode Gate/Up 时延 MAPE **26.61% → 2.55%**，72 次 Down **17.63% → 2.34%**。采用原计数报告中的 6 个 NCU 配对，Gate/Up **22.87% → 5.43%**，Down **10.34% → 8.38%**。两种采集均显示改善，结果各自按本采集方式对比。4K 的 Decode 设备时间从 **27.60 → 23.99 ms**，固定提交时间轴下，总完成时间仍为 **74.66 ms**。两个长度上，全层组和组合组的所有 Prefill 节点记录逐字节一致，整请求逐节点 HBM 读写计数一致。 [全层时间线配对](4k-paired-results/operator_breakdown.csv) · [原 NCU 配对](results/operator_breakdown.csv)

4K 的全层 QKV、输出投影在 Nsight Systems 上的时延 MAPE 分别从 **6.77% → 9.53%**、**7.40% → 9.09%**。新采第 1–3 层的 NCU 读量和时延都改善，36 层时间线仍显示完整 Prefill 偏快。组合配置适合读量和 Decode 算子精度的对照，整请求时延精度仍受 Prefill Attention、Gate/Up 和提交时间轴影响。

额外试了复用同一个 128 B 标签的查找结果。2K 首层的三对短回放均逐字节一致，墙钟中位数从 **66.57 → 66.72 s**，组合配置继续使用原标签实现。 [CPU 等价试验](runs/cpu-tag-summary.csv)

本轮完成的 17 次模拟和 7 次硬件探针或采集，各进程墙钟合计 **13,266.30 s**。其中第一次 Nsight Systems 采集存在 CUDA 轨迹未及时刷盘的问题，第二次显式结束采集区间后完成配对。三个中止的三算子长回放另耗 **2,502.37 s**。长回放和多数对照并行执行。 [中止记录](runs/stopped.csv)

## 复现

从 `yiming` 执行，模拟结果写入新目录。

```bash
bash v3-hbm-replay-fix-20261203/build.sh
bash v3-hbm-replay-fix-20261203/build.sh --probe
python3 -B v3-hbm-replay-fix-20261203/run.py \
  v3-hbm-replay-fix-20261203/runs/recheck --length 2048 4096 --modes coverage-profile
python3 -B v3-chain-optimization-20261203/evaluate.py \
  --runs v3-chain-optimization-20261203/runs/wave-weights v3-hbm-replay-fix-20261203/runs/recheck \
  --output v3-hbm-replay-fix-20261203/recheck-results
```
