# yiming 分支设计与使用

`yiming` 从 `yujie` 的 `e60046c` 派生。`yujie` 已经有 SGLang 捕获驱动的 Qwen3 回放、GPU 白盒算子模型、HBM／HBF 两条供数路径和 HBF 通用页写回。这个分支新增**可按地址表达读写争用的 HBM 模型**，加速了宿主机 L2 回放，并增加了 GPU L2 脏扇区写回和 HBF 接收端观测。当前默认 `coverage` 合入了 `dev@ba98c2b` 的 slice 映射与读返回，采用脏扇区写回及按每 pin 数据率设置的 HBM 参考拓扑。使用 [测试报告](VALIDATION_YIMING.md) 选择实验配置。

## 1. GPU、HBM 和 HBF 在一次请求中做什么

GPU 白盒用捕获的 kernel、启动形状、依赖和供数模型推进虚拟时间。`coverage` 让 36 层 Prefill 的 QKV 和输出投影使用详细回放。QKV 可以按 CTA 和 tile 生成地址，输出投影和 FFN 等路径会按 CTA 波次推送权重读，另一些内核使用较粗的分组模型。GPU L2 决定哪些请求命中、合并或需要向下一级发出。`coverage-profile` 在此基础上还保留 `yujie` 的两类 Decode GEMM 返回速率标定，适用于匹配到的 A100 HBM-only 形状。

| 流量 | 数据路径 | 需要保持的顺序 |
| --- | --- | --- |
| GPU 读本地 HBM | GPU 发出读 → L2 查找 → 未命中片段进 HBM → 回填 L2 → 按 slice 返回 → 上层消费 | 同一笔读只有所需片段全部就绪才宣布完成。L2 命中可直接由 L2 供数。 |
| GPU 写本地 HBM | GPU 写先更新 L2。缓存逐出脏扇区时，将写入提交 HBM | 后发的同地址 HBM 读要等在途脏扇区写回。独立片段可以先发。 |
| HBF 读，`staged` | SDK 读出 4 KiB 页 → RX 中转 → 写入预留的 HBM 副本槽 → GPU 按副本地址从 HBM 读回 | HBM 写完成后公布副本可读，再释放 RX 额度和唤醒读者。副本以 HBF 源页、HBM 目的页和槽位代号配对。 |
| HBF 读，`direct` | SDK 读出 4 KiB 页 → LHB SRAM → GPU 返回端口 | LHB 写入完成后可读。此路径省去 HBM 副本填充和读回。 |
| HBF 写回 | 本地 HBM 源页 → TX 写入／读出 → HBF SDK 页写 → ACK 释放 TX 槽 | 调用方保证源页已经可读并在写回期间稳定。SDK 的 ACK 表示设备易失缓冲接收，持久化属于另一完成点。 |

**staged 写和 GPU 读既可能重叠，也可能排队。** HBF 源地址决定从哪取页，HBM 目的地址决定往哪里写。staged 写、GPU 读本地 HBM 和副本读回都按它们实际访问的 HBM 地址走同一套服务模型。若它们访问不同数据口，可并行传输。落在同一个数据口时，就竞争带宽并支付读写切换代价。若 GPU 想读取正在填的那个副本，必须满足写后读依赖，无论其他口是否空闲。接收端额外搬运 `hbf_return` 只有在传输链路确实独立于 SDK 已计费的 HBF 前端时才有物理含义。 [内存实现](src/memory.cpp) · [HBF 写回接口及用法](src/writeback/README.md)

## 2. 相比 yujie 新增的实现

### HBM 从一个共享服务口扩展到按地址分流

| 入口 | 资源模型 | 适用问题 |
| --- | --- | --- |
| `--shared-hbm` | 用既有总带宽和固定完成延迟服务读写。各地址共用一个服务口 | 与已有 A100 HBM-only 结果对照，快速回放 |
| `--hbm-groups` | 按条带把地址分到多个组。每组有独立读写排队、数据服务和方向切换；跨组的请求等所有部分返回 | 用较低开销检查地址集中与组间并行 |
| `--hbm-topology` | 每个物理通道有两个伪通道数据口，二者共享列命令发射时隙。每个口有独立的读写队列、读批次限制和 32 B burst 服务 | 检查同口竞争、只共享命令和跨物理通道并行 |

伪通道调度先按目标地址分流，再找可以发出的 burst。两条伪通道都有请求时轮转选口，就绪的需求流量可优先于后台流量。每个伪通道存在写请求时，连续读的批次受配置限制。默认参考拓扑分开调度列命令、命令到首拍和数据总线，完成事件取最后一拍。要模拟 bank 与已激活行，传入 `--hbm-topology configs/a100-pcie-80gb-hbm-bank-reference.txt`。该配置采用公开 HBM2e 参考组织和线性地址映射，处理行命中、ACT、PRE、写恢复、bank group 发令间隔与四激活窗口。它适用于验证资源关系和地址敏感性。实际 A100 地址映射、控制器重排与刷新仍需各自验证。 [调度代码](src/hbm_topology.hpp)

纯带宽队列可以对连续片段只按字节计时。按地址分流会用到片段的实际地址，因此部分 Decode Split-K 和单波次 GEMM 保留矩阵逐行的步长，避免把离散的权重误压成一段连续访问。缺少可信地址的纯字节 Attention 校准模式会被地址级 HBM 路径拒绝。仿真地址和硬件物理地址之间的关系仍是独立的校验项。 [回放地址生成](src/qkv_replay.cpp)

256 B 条带、40 个物理通道和 80 个伪通道是参考配置。窗外线性规则为 `floor(address / 256) % 80`。`page-interleave` 在取模前再加 `floor(address / 4096) + floor(address / 65536)`，使跨页步长不会一直重复同一组热点。显式地址窗优先，便于设计可复现的同口／异口测试。页号轮转改善了部分 A100 地址分布统计，但独立地址对结果有退步。物理通道组织依据 HBM 文档，映射公式和队列深度属于本分支的实验参数。 [AMD HBM 拓扑](https://docs.amd.com/r/en-US/pg276-axi-hbm/HBM-Topology) · [GPGPU-Sim A100 参考配置](https://github.com/accel-sim/gpgpu-sim_distribution/blob/e10018b67a4b668e7b43f89280cf67624f1df4ff/configs/tested-cfgs/SM80_A100/gpgpusim.config)

### L2 的宿主机存储提速

GPU tag 模型此前就使用 128 B 行和 32 B 扇区。旧 C++ 扇区状态用独立哈希节点保存，现在按 `(路由, 128 B 对齐地址)` 查一次行节点，在节点内访问四个扇区槽。每个槽仍保留其有效掩码、在途填充和副本代号，tag 替换仍按既有逻辑。每个 L2 对象还有内存池，复用索引和在途请求等小对象。构建时能找到 `libtcmalloc_minimal.so.4` 就自动链接，进一步减少整个模拟进程的分配开销。这些改动降低的是**宿主机模拟墙钟**，逐算子账本和资源计数的等价性已另行验证。 [L2 实现](src/gpu_l2.hpp) · [构建脚本](build.sh)

### GPU L2 脏扇区、HBF 写回及可见性

demand 回放默认采用 GPU L2 写回。写入先更新 L2，逐出后才提交 32 B HBM 回写。同一扇区的重复写可以在 L2 合并。HBM 跟踪尚未完成的脏扇区，读取只有在地址重叠时才等待该扇区完成。写回时也让 Prefill FFN 按 tag 回放，权重可以逐出此前的激活和 KV。`yujie` 已提供的 HBF 页写回接口继续保留，`yiming` 将 HBM 源页读、HBM 放置时的 TX 读写和 staged 填充一起接到所选 HBM 后端。独立的 `--writeback` 页清单基准仍计算自己的简化供数路径，适合检查接口和 SDK 流量，联合争用使用 `Memory` 联调入口。 [接口](src/memory.hpp) · [联调测试](tests/test_systemc_writeback.cpp)

### 可观察的事件和计数

- `model_nodes.csv` 的 `hbm_local_read` 等字段记录提交的有效字节。伪通道模式附加 `hbm_wire_read_bytes` 和 `hbm_wire_write_bytes`，按发出的完整 32 B burst 计费。后台请求有可能在提交它的算子之后发出，节点列按**发出时**归属。
- `memory_usage.json` 给出全程 burst、切换、队列峰值及信用等待。GPU 本地读和 staged 写的重叠按每条读数据口累计，同一条读遇到多个 staged 写只算一次。累计值是总线占用交集，单位为 fs。
- Hybrid 原生 worker 设置 `V3_HBF_RECEIVER_TRACE=1` 后输出 `hbf_receiver.csv`。用 SDK 请求号配对 `sdk_accept`／`sdk_complete`，用源页、目的页、代号把 RX、HBM 副本发布和首次 GPU 供数接起来。虚拟事件都走同一飞秒时钟。

## 3. 如何构建和选择开关

仓库延续 `yujie` 的本地依赖。完整 LongBench 要准备原 v3 的捕获与模板、三套依赖目录以及 SystemC 2.3.4 和 SSN HBF SDK 0.2.0。参见 [依赖清单](README.md#环境和外部文件)。`V3_DEPENDENCY_ROOT` 指向同时包含 `v3-chain-optimization-20261203`、`v3-read-accuracy-20261203` 和 `hbf-cosim-v3-latest` 的目录。原捕获配置中仍有绝对路径，换机器时需迁移对应采集文件。SystemC 和 SDK 可用 `SYSTEMC_ROOT`、`HBF_SDK_ROOT` 指向本机安装。源码仓库与已授权的 SDK 安装、LongBench 原始采集、权重和构建产物分别管理。

在仓库根目录执行。`--last-layer 0` 截到第 0 层，每步仍照常跑。完整 36 层使用 `bash build.sh`，运行时省略 `--last-layer`。

```bash
bash build.sh --probe
out="runs/hbm-review-$(date +%s%N)"
python3 -B run.py "$out/current" --length 2048 --last-layer 0
python3 -B run.py "$out/shared" --length 2048 --modes coverage-profile --last-layer 0 \
  --shared-hbm --no-l2-slices --l2-write-through
python3 -B run.py "$out/groups" --length 2048 --modes coverage-profile --last-layer 0 \
  --hbm-groups 4 256 13.889 6.614

cat > "$out/page-topology.txt" <<'EOF'
40 256 64 64 16 0.661376 13.889 6.614
page-interleave
EOF
python3 -B run.py "$out/pc" --length 2048 --modes coverage-profile --last-layer 0 \
  --hbm-topology "$out/page-topology.txt"
```

组模式的参数依次是组数、条带 B、读转写 ns、写转读 ns。伪通道文件首行依次是**物理通道数、条带 B、每口读队列深度、写队列深度、连续读 burst 上限、共享列命令间隔 ns、读转写 ns、写转读 ns**。可追加 decimal 地址窗 `begin end first_pseudo_channel pseudo_channels`，区间左闭右开，按条带对齐、按地址从小到大排列。可选项各写一行。

| 位置 | 开关 | 状态和用法 |
| --- | --- | --- |
| `run.py` | `--modes coverage`、`coverage-profile` | 默认 `coverage` 启用全层 Prefill QKV／输出投影和下行所列的七项回放修正。`coverage-profile` 启用全层 Prefill QKV／输出投影和匹配形状的 A100 Decode Gate/Up、Down 返回速率校准，修正项按需显式开启。 |
| `run.py` | `--hbm-sector-fill`、`--qk-grid-stride`、`--rope-fp32-table`、`--norm-in-place`、`--kv-index-replay`、`--elementwise-operands`、`--input-copy-replay` | `coverage` 默认开启这七项。其他模式用表中正向参数开启。各模式都可加相应的 `--no-...` 逐项关闭，便于复现实验。 |
| `run.py` | `--modes control`、`read-profile`、`split-k`、`attention-trace` | 保留的单因素对照。`attention-trace` 只支持 `--length 4096 --last-layer 1`。`--profile-roles` 可改供数标定对象，默认 `gate_up down`，`oproj` 仅用于对照。 |
| `run.py` | `--hbm-groups`、`--hbm-topology`、`--shared-hbm` | 三选一。`coverage` 省略时选仓库的 A100 80 GB PCIe 参考伪通道配置。其他回放模式省略时沿用共享队列。 |
| `run.py` | `--l2-write-back`、`--l2-write-through` | 写回为 demand 默认，脏逐出占 HBM 资源。`--l2-write-through` 复现先写 HBM、后更新 L2 的历史策略。 |
| `run.py` | `--no-l2-slices` | 恢复双分区线性组索引和共享 L2 返回。省略使用 `dev` 的 slice 映射和分片读返回。当前按历史 L2 有效吞吐的 1/80 建模每个 slice 的读返回能力。 |
| `run.py` | `--legacy-hbm-gpu-return` | 恢复历史 HBM 到 GPU 的独立返回端口。普通 `coverage` 由 HBM 完成事件直接触发 L2 回填。`coverage-profile` 和 `read-profile` 显式保留历史端口及形状配置。 |
| `run.py` | `--ffn-weight-tags` | 保留 Prefill FFN 的 CTA 波次和 tile 地址，让大权重也进入 L2 查找、回填和替换。可以单独对照，可与 `--l2-write-through` 一起使用，单独评估写策略。 |
| 拓扑文件 | `page-interleave` | 窗外使用 4 KiB、64 KiB 页号轮转，省略时用线性条带。 |
| 拓扑文件 | `completion-credits` | 在 burst 服务和配置的完成延迟都结束后归还信用。省略时发出后即可补位。输入深度仅为实验设置。 |
| 拓扑文件 | `effective-read-service` | 本地 HBM 读和 staged 副本读共用一次有效服务，跳过额外 GPU 返回排程。与 `coverage-profile`、`read-profile` 的按形状标定互斥，搭配 `--modes coverage`。direct 仍使用返回端口。 |
| 拓扑文件 | `write-data-completion` | 最后一个写 burst 离开数据口即完成本次 HBM 写，仍计同口写转读间隔。 |
| 拓扑文件 | `column-data-latency READ_NS WRITE_NS` | 在列命令和数据总线之间显式计算读写等待，单位为 ns。旧对照需要 `write-data-completion`，并保留配置的总读等待预算。 |
| 拓扑文件 | `column-command-turnaround` | `coverage` 默认配置启用。按上一笔列命令到下一笔反向列命令计算读写切换间隔，同时独立检查伪通道上数据不重叠。要求 `column-data-latency`。旧文件省略该选项时按数据结束后的总线间隔计时。 [GPGPU-Sim 命令定义](https://github.com/accel-sim/gpgpu-sim_distribution/blob/dev/src/gpgpu-sim/gpu-sim.h#L270-L277) |
| 拓扑文件 | `device-data-completion` | 与 `column-data-latency` 配套。读写 HBM 完成都取最后一拍，跳过历史固定传播。GPU 返回、L2 和副本依赖仍由后续事件计时。用于观察时序边界，芯片外部路径的时延需单独验证。 |
| 拓扑文件 | `data-bus-gbps GBPS` | 为伪通道数据总线提供独立的合计线速。旧标称总量对照可用 `1935`。各伪通道均分线速，实际吞吐由地址分流、队列、命令间隔与返回路径决定。省略时沿用历史有效带宽，便于复现基线。 [A100 规格表](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf#page=1) |
| 拓扑文件 | `data-pin-gbps GBPS` | 规定每 pin 的物理数据率。默认 A100 参考用 3.024 Gb/s/pin，每口 64 bit，得到 24.192 GB/s，80 个数据口的理论合计是 1,935.36 GB/s。实际吞吐由调度和请求产生。 |
| 拓扑文件 | `bank-row-timing BANKS ROW_BYTES tRCD tRP tRAS tRTP tWR tRRD_S tRRD_L tFAW tCCD_S tCCD_L` | 给每个伪通道添加 bank 状态，时序量均为 ns。要求线性伪通道地址映射和 `device-data-completion`。提供的参考文件采用厂商公开的 32 bank、1 KiB 行与 DRAMsim3 参考时序。 [Micron HBM2e 组织](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A275edf31-79e3-4b6c-8bbd-a233babe9281/renditions/original/as/micron-hbm2e-memory-wp.pdf#page=5) · [DRAMsim3 参考时序](https://github.com/umd-memsys/DRAMsim3/blob/master/configs/HBM2_8Gb_x128.ini) |
| 拓扑文件 | `bank-row-lookahead` | 队首等行命令或激活时，在本方向已准入的请求窗口里找其他 bank 的最老请求。有及时可发的行命令时，允许提前激活。反方向没有排队请求时，也允许提前预充电。列命令仍按原顺序。用于和原队首模型做调度对照。 |
| 拓扑文件 | `bank-group-interleave` | 在伪通道内部把相邻的 32 B 突发交替分给两个 bank group。要求启用 bank 时序。用于验证 bank group 地址布局对列命令等待的影响，其参考布局来自 AMD HBM IP。 [AMD PG276](https://docs.amd.com/r/en-US/pg276-axi-hbm/HBM-Address-Map-and-Protocol-Considerations) |
| LongBench 回放 | `--decode-steps N` | 完整复放 Prefill 后继续 N 步已采集的 Decode。省略时复放所选请求的全部已采集步数。每步的宿主机耗时写入 `result.json` 的 `sim_wall_s`。 |
| QKV 实验 | `--decode-qkv-loop-ldsm` 和 `V3_QKV_PANEL_TRACE=1` | 前者从实采 SASS 把 Decode QKV 的 LDSM 计入序言和 K 循环，适用于匹配的地址级回放。后者记录首步 Decode 第 0 层的各 CTA 供数与计算事件，两者可独立使用。 |
| Split-K 实验 | `V3_OVERLAP_SPLIT_EPILOGUE=1` | 对串行 Split-K 的 Prefill GEMM，前一分片发布结果后允许独立输出条带各自读回与写出。同一条带保留先读再写的依赖。 |
| 构建 | `TCMALLOC_LIB=/path/to/libtcmalloc_minimal.so.4` 或 `TCMALLOC_LIB=` | 可指定动态库，或显式选系统分配器。通常由构建自动发现。L2 行索引和内存池总是生效。 |
| 构建及诊断 | `bash build.sh --tag-probe`，以及 `--tag-probe [--tag-hint]` | 旧 tag 查找微优化的独立 worker。日常用标准 worker。 |
| Hybrid 原生 worker | `V3_HBM_TOPOLOGY=/absolute/file`、`V3_HBM_CHANNEL_GROUPS='4 256 13.889 6.614'`、`V3_GPU_L2_WRITE_BACK=1`、`V3_HBF_RECEIVER_TRACE=1` | 拓扑与通道组仍二选一，回写和接收端日志可独立控制。由 Hybrid 调用方传给 worker。仓内 `run.py` 回放 HBM-only，筛除外层 `V3_*` 实验变量，使用其 CLI 参数。 |

`run.py` 固定启用已有 FFN `wave-weights`。采用 L2 写回时，FFN 走标签路径以表达权重对缓存的逐出。HBF 端到端的 LongBench 用工作区配套 Hybrid 驱动。仓库内可直接跑下列联调构建，验证三种资源关系、可见性及 HBF 写回。

```bash
bash build.sh --test-l2
build/test_l2_storage
bash build.sh --test-hbm-topology
for mode in solo same peer independent fairness multi map page-map credits write-data-completion; do
  build/test_hbm_topology "$mode"
done
bash build.sh --test-writeback
build/test_hbf_writeback_sdk sram
build/test_hbf_writeback_sdk hbm
```
