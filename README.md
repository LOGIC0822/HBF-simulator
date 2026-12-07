# v3 HBM 回放修正

这份代码用 v3 模拟器回放 Qwen3-8B 的 LongBench 请求，补齐 Prefill 各层的 QKV 和输出投影读取，并用 A100 探针的读速率校准 Decode 的 Gate/Up 和 Down。原实验的对比数据和结论见 [REPORT.md](REPORT.md)。报告里的历史采集路径对应原实验工作区。

`yiming` 分支相对 `yujie` 的模型改动、开关和复现命令见 [设计与使用](DESIGN_YIMING.md)。A100 的逐算子、完整请求配对、宿主机加速及 HBF 联调结果见 [测试与设计审查](VALIDATION_YIMING.md)。

| 路径 | 用途 |
|---|---|
| `src/` | C++ 回放、HBM/L2 模型和 CUDA 读带宽探针 |
| `src/writeback/` | HBF 通用页写回接口说明、独立写回基准 |
| `run_v3.sh`、`prepare_v3.sh`、`v3-runtime.patch` | 准备运行副本，统一配置编译、离线回放和 SGLang 接入 |
| `build.sh`、`run.py` | 编译回放程序和运行离线实验 |
| `a100-prefetch/timings.csv` | `coverage-profile` 读取的 A100 校准样本 |
| `capture_4k.sh`、`score_*.py` | 采集和比较 4K 硬件计数及时间线 |
| `build/`、`runs/` | 本地编译产物和新回放结果 |

MoE 权重分层、共享前缀、会话恢复和块稀疏 KV 的运行方式见[场景回放说明](scenarios/README.md)。

## 环境和外部文件

回放在 Linux x86-64 上通过 CPU 运行。需要 Python 3.10 或更高版本、支持 C++17 的编译器、GNU `time`、SystemC 2.3.4 和兼容的 SSN HBF SDK 0.2.0。重新采集 A100 数据另需 CUDA、相应的 Nsight 工具和原实验的 Docker 环境。

当前回放需要原 v3 基线的头文件和采集输入。默认从本项目的父目录寻找下列项目。本机的复制版本可以直接从 `/home/ms-admin/workspace1/yiming` 读取依赖。也可以设置 `V3_DEPENDENCY_ROOT` 指向包含这三个项目的目录。原基线的部分采集配置使用绝对路径，换机器时需按基线配置准备对应目录。

| 本地位置 | 所需内容 |
|---|---|
| `../v3-chain-optimization-20261203/` | `native/`、`gpu_simulator/`、`run.py`、`evaluate.py`、`measurements.py`，以及 `runs/wave-weights/{2048,4096}/wave-weights/` 下的 `read.json` 和 `model_nodes.csv` |
| `../v3-read-accuracy-20261203/runs/attention/` | 2K 回放的 `first-wave-partitions.txt` |
| `../hbf-cosim-v3-latest/verification/` | `oproj-diagnosis/config/prompt-{2048,4096}.json` 和 `accuracy-optimization/gpu/` 下的原请求记录 |

构建脚本使用基线工作区 `/home/ms-admin/workspace/xinhaozhao/ali`。在该目录下准备以下文件。

| 相对基线工作区的路径 | 所需内容 |
|---|---|
| `results/qwen3-v3-operator-optimization-20261201/` | `config/captured.json` |
| `results/qwen3-attention-physical-l2-20261130/deps/systemc-install/` | `include/systemc` 和 `lib/libsystemc.so` |
| `sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830/` | 从授权渠道取得的 SDK，构建时链接 `lib/libssn_hbf.a` |
| `results/hbf-cosim-v2-longbench-hbm-20261127/evidence/` | v3 基线引用的预测参数、权重布局等输入 |
| `results/qwen3-longbench-whitebox-20261127/` | `ir/instruction_index.json` 及其引用的 QKV cubin 和 SASS 文件 |
| `results/qwen3-attention-trace-driven-20261130/demand/2048/template.bin` | 2K 注意力访存轨迹 |

SDK、模型权重和完整采集文件留在本地工作区。仓库随附的 `timings.csv` 只含读带宽探针的数值。可以用 `SYSTEMC_ROOT` 和 `HBF_SDK_ROOT` 指定本机的安装路径。

### 源码与运行目录分开存放

`prepare_v3.sh` 接收归档基线和新运行目录两个路径。它把 Python 配套代码和 C++ 头文件复制到运行目录并应用本仓库的协议补丁，已有回放数据通过链接引用归档位置。`build.sh` 读取此仓库的 `src/`，编译时记录源码、配套头文件、Python 协议和链接依赖的 SHA-256。离线回放与 SGLang 在启动前核对 worker 及其清单。需求回放握手另校验节点协议版本。

| 环境变量 | 用途 |
| --- | --- |
| `HBF_CHAIN_ROOT` | 由 `prepare_v3.sh` 生成的配套 v3 运行副本。 |
| `HBF_BUILD_DIR` | worker 的构建和查找目录，默认是此仓库的 `build/`。 |
| `HBF_WORKSPACE_ROOT`、`HBF_RESULTS_ROOT` | 工作区和实验结果根目录。后者默认是工作区的 `results/`，GPU 标定、指令证据和归档读配置中的 Attention 轨迹也从这里查找。 |
| `HBF_SDK_ROOT`、`HBF_SYSTEMC_ROOT` | 合作方 SDK 和 SystemC 安装目录。SystemC 也接受 `SYSTEMC_ROOT`。 |
| `HBF_CAPTURE_DIR`、`HBF_READ_ACCURACY_ROOT`、`HBF_VERIFICATION_ROOT` | 前向捕获、2K Attention 分区记录、原请求和参考数据。 |

在本工作区，从本仓库调用 `bash run_v3.sh prepare [ARCHIVED_CHAIN]` 准备配套运行副本，然后调用 `bash run_v3.sh smoke`。原工作区入口 `hbf-cosim-v3/artifacts/hbf-replay/run.sh` 也转发到同一脚本。`build`、`replay` 和 `sglang` 子命令共用配置。`docker OUTPUT [SGLang 参数]` 挂载配置中的 worker、依赖和输入，以已有镜像运行 CPU 联调。

## 编译和运行

进入本项目目录，先用 2K 输入验证第 0 层。每次运行都生成一个新的输出目录。

```bash
bash run_v3.sh smoke
```

脚本打印回放输出路径，结果位于其下的 `2048/coverage-profile/`。先看 `result.json` 里的模拟耗时和 HBM 读写量，逐算子结果在 `model_nodes.csv`，进程用时和内存记录在 `process.time`。用 `bash run_v3.sh score-prefix OUTPUT --length 2048 --case 2048 coverage-profile DIRECTORY` 生成与 A100 配对的误差表，`DIRECTORY` 指向这次回放结果。

L2 回放在宿主机上按 128 B 行索引扇区，并通过每个 L2 对象的内存池复用存储。回放仍分别处理各扇区的命中、缺失和填充。构建时编译器能找到 `libtcmalloc_minimal.so.4` 就默认链接 TCMalloc，找不到时使用系统分配器。可显式设置 `TCMALLOC_LIB` 指定库路径，或设为 `TCMALLOC_LIB=` 以复现系统分配器对照。L2 跨行合并、局部写入和逐出的回归测试用 `bash build.sh --test-l2` 和 `build/test_l2_storage` 运行。

## GPU L2 Slice 默认配置与对照

标准 A100 worker 默认使用 Slice 映射和分片读返回。每分区 40 个 slice，每片 256 组，L2 共 40 MiB。地址使用 256 B 条带和高位 XOR 组索引，保留已有 home 分区、替换策略和按地址的在途合并。固定跨片合并窗口通过专门开关配置。映射使用仿真地址。

| 离线参数 | Docker 或原生 worker 环境变量 | 作用 |
| --- | --- | --- |
| `--no-l2-slices` | `V3_L2_SLICE_MAPPING=off` | 复跑原双分区组映射与共享返回基线。 |
| `--l2-slices` | `V3_L2_SLICE_MAPPING=xor` | 显式选择 Slice 映射，使用共享返回。 |
| `--l2-slice-merge-ns NS` | `V3_L2_SLICE_MERGE_NS=NS` | 对 HBM 读，跨入口 slice 且晚于窗口的缺失可以发起自己的填充。同入口 slice 的在途合并沿用原规则。 |
| `--l2-slice-return` | `V3_L2_SLICE_RETURN=1` | 在显式选择映射时启用 80 个独立返回口，使用与标准默认相同的均分预算。 |

两个时序选项都要求启用 Slice 映射。标准 `attention-kernel` 使用同一默认值，显式自定义 L2 几何或组映射时采用对应对照配置。worker 的 `memory_usage.json` 记录实际是否分片返回、合并窗口和排队计数，单内核入口把这些字段写入 CSV。

## HBM 通道组对照

传入 `--hbm-groups 4 256 13.889 6.614` 可开启实验队列，依次指定组数、地址条带字节数、读转写和写转读等待（ns）。每组分配等份 HBM 带宽，按实际 HBM 本地或副本地址分流，分拆的一笔上层请求等所有组返回后完成。当前条带取模是对照用映射，方向切换时序也是试验输入。默认命令继续使用原共享端口。

### HBM 伪通道实验

`--hbm-topology FILE` 启用两级控制器，与 `--hbm-groups` 二选一。每物理通道有两个独立的伪通道数据口，两者共享列命令发射时隙。每个数据口有有限读写队列，按 32 B burst 仲裁。读可以在 staged 写的 burst 之间插入，配置的读批次限制连续发读的次数。命令与数据开始在这一层合并推进，未引入 bank、行状态或 ACT/PRE 时序。

配置文件首行依次为物理通道数、条带字节、每伪通道读队列深度、写队列深度、读批次上限，以及列命令间隔、读转写和写转读的纳秒数。可追加按起始地址排序的十进制地址窗，每行依次为 `begin end first_pseudo_channel pseudo_channels`。区间左闭右开且与条带对齐，从窗内起始伪通道轮转。窗外按全体伪通道轮转。伪通道编号从零开始，编号除以二得到物理通道。地址窗口用于可复现的设计假设或已验证的映射。

首行后还可以各写一项实验选项。

- `page-interleave` 在显式地址窗外用 4 KiB、64 KiB 逻辑页号轮转条带。用于测试跨页步长导致的通道热点，页号属于仿真器地址。
- `completion-credits` 令 burst 信用在数据服务和配置的传播时延完成后归还。信用用尽时请求留在上游等待。队列深度是实验输入，可以用 `hbm_credit_wait_intervals` 核查是否产生了空闲等待。
- `effective-read-service` 将 HBM 速率和传播视为 HBM 本地读及 staged 副本读的整体供数成本，直接在该阶段完成后通知 GPU。它与按算子套用 GPU 返回速率的模式互斥。direct SRAM 读仍走 GPU 返回端口。
- `write-data-completion` 在最后一个写 burst 离开数据口后报告写入完成。该实验用来检验是否需要把实机冷读探针的固定附加延时也计入写入。同数据口后续读取仍遵守写转读间隔。

示例以本机工作区为准。`read.json` 的 1,766 GB/s 来自 A100 80 GB PCIe 的 256 MiB 连续读探针。控制器将这项总带宽预算等分给伪通道。实际回放速率取决于地址分布、排队、方向切换以及 GPU 返回端口。示例中的地址映射、命令间隔、切换时序和仲裁参数用于模拟实验，尚未通过 A100 物理通道验证。队列深度限制控制器内部的准入计数，上游等待区可以继续接收请求。

```bash
bash run_v3.sh build --probe
out="$(cd .. && pwd)/results/hbm-topology-$(date +%s%N)"
mkdir -p "$out"
printf '%s\n' '40 256 64 64 16 0.661376 13.889 6.614' > "$out/topology.txt"
bash run_v3.sh replay "$out/replay" --length 2048 \
  --modes coverage-profile --last-layer 0 --hbm-topology "$out/topology.txt"
bash build.sh --test-hbm-topology
for mode in solo same peer independent fairness multi map page-map credits write-data-completion; do
  build/test_hbm_topology "$mode"
done
```

`memory_usage.json` 记录读写 burst、最初等待控制器准入的 burst、各方向的队列峰值和数据段重叠。重叠以每条 GPU 读数据总线为单位累计，在同一段内遇到多个 staged 写只计一次。`model_nodes.csv` 中原有 HBM 字节字段记录提交给 HBM 的有效字节。伪通道模式另记 `hbm_wire_read_bytes` 和 `hbm_wire_write_bytes`，按该节点期间发出的 burst 数乘 32 B 计费。存在后台流量时，burst 可能在提交它的节点之后发出。

Hybrid worker 收到 `V3_HBF_RECEIVER_TRACE=1` 时输出 `hbf_receiver.csv`。该文件用同一飞秒时钟记录 SDK 接受与完成、可选外层端口的发包和发送结束、RX 接收、HBM 副本写提交及发布，以及每个副本首次向 GPU 供数。SDK 事件保留请求编号，副本事件同时保留 HBF 源页、目标页和代号。`hbf_return` 只用于建模 SDK 完成之后单独存在的搬运链路。厂商 SDK 0.2.0 已报告其 HBF 前端的 `wire_bandwidth_GBs`，同一段 HBF 主机传输在端口配置中只应计一次。HBM 物理接收完成要用目标设计的接收端信号另行核对。

`run.py --l2-write-back` 在 demand 回放中启用 GPU L2 先接受写入，脏扇区逐出后送 HBM。和在途回写重叠的 HBM 读片段等待相应写完成，同批其余片段可以先发。这个模式使用 FFN 权重的 L2 tag 回放，以表达权重流造成的逐出。`model_nodes.csv` 记录脏回写提交、完成的字节以及读片段等待次数。`memory_usage.json` 还记录 GPU 写载荷、请求结束仍驻留于 L2 的脏扇区数、峰值在途回写字节。该模型用 32 B 扇区计回写，写回请求进入 HBM 资源模型，L2 写回队列的物理容量仍待验证。

完整回放 2K 和 4K 请求。

```bash
bash run_v3.sh build
out="$(cd .. && pwd)/results/coverage-profile-full-$(date +%s%N)"
bash run_v3.sh replay "$out" --length 2048 4096 --modes coverage-profile
```

输出位于 `$out/{2048,4096}/coverage-profile/`。完整回放通常需要几十分钟。4K 评分可用 `bash run_v3.sh score-4k OUTPUT --run coverage-profile DIRECTORY --timeline-dir TIMELINE --counters-dir COUNTERS` 显式选择回放和硬件采集目录。

## HBF 写回

[写回说明](src/writeback/README.md)包含直接调用 `Memory::writeback_page()` 和页清单基准的用法。内存模型与 SystemC 适配器从本仓库一同编译。启用写回时，调用方配置 TX 容量并显式提交页写请求。现有 `run.py --modes coverage-profile` 仍执行原来的 HBM 回放。

用与回放程序相同的 SDK 适配器验证直接写回及读回。

```bash
bash build.sh --test-writeback
build/test_hbf_writeback_sdk sram
build/test_hbf_writeback_sdk hbm
```
