# HBF Simulator v5

HBF Simulator 是一个面向大模型推理的 **HBM 与高带宽闪存（HBF）联合时序模拟器**。给定相同的请求，可以改变权重和 KV 的放置位置、缓存容量或链路带宽，观察 GPU 等待时间、HBM 读写量和 HBF 页传输次数如何变化。

当前支持单 GPU 上的 Qwen3-8B BF16，可以回放前 1～36 层，覆盖单请求和多请求的 Prefill 与 Decode。模拟器在 CPU 上运行。前端 **hisim** 基于 SGLang Simulator，使用给定的 token 和 dummy 模型驱动调度。HBF SDK 提供读写事务时序。回放不计算模型输出的数值，也不评价生成质量。

[系统架构](#系统架构) · [快速开始](#快速开始) · [三条路径对照](#三条路径对照) · [多请求与写回](#多请求与写回) · [配置与输出](#配置与输出) · [验证范围](#验证范围) · [代码导航](#代码导航)

## 系统架构

**统一执行中间表示（IR）描述内核要做什么，事件引擎决定这些操作何时执行。** hisim 负责请求到达、组批和 KV 槽位分配。一个会话内的所有前向共用一个常驻 C++ Worker，保留 L2、已加载的副本、KV 映射和 HBF 设备时钟。

```mermaid
flowchart TB
    S["hisim 请求调度"] -->|批次、token、KV 槽位| F["前向图与地址绑定"]
    I["统一执行 IR"] --> F
    F -->|内核、地址、依赖| G
    G -.->|前向完成时刻| S
    subgraph W["常驻 C++ Worker"]
        G["GPU 执行与访存发射"] <--> L["共享 L2"]
        L <-->|Local| H["HBM 控制器与存储"]
        L <-->|Direct / Staged| X["Hybrid 供数与 KV 写回"]
        X <-->|副本搬运、KV 源页读取| H
    end
    X <-->|4 KiB 页请求与完成事件| D["SystemC 适配器与 HBF 时序库"]
```

### 一次前向怎样执行

1. **生成内核计划。** 前端从支持的 Triton、TileLang 编译产物及实采内核信息中提取分块、计算量、地址表达式和操作依赖。预编译 GEMM 还需要匹配的启动配置和访存轨迹。计划可以复用，命中率和完成时刻在回放时计算。
2. **绑定本批数据。** hisim 选出请求后，前端根据实际形状和 KV 槽位绑定权重、前缀与临时张量，检查容量和读写依赖。融合批次由多个请求共用一次内核启动。内核并发则允许不同启动在依赖满足时共享 GPU。
3. **按数据就绪推进。** Worker 把线程块（CTA）派发到有余量的 SM。访存先查 L2，相同的在途缺失可以合并。等待操作数的 CTA 仍占用驻留资源，其他就绪 CTA 可以继续。连续计算可以合并处理，遇到新的依赖或资源竞争时重新调度。
4. **同步设备时间。** SystemC 适配器将页请求提交给 HBF SDK。设备繁忙时保留请求，等资源可用后重试。完成事件回到 Worker 后，数据还要经过相应的回传和缓冲路径才能交付。
5. **反馈给调度器。** 返回的数据只唤醒对应的消费者。当前前向完成并满足写回要求后，Worker 将完成时刻交回 hisim，调度器据此推进下一批。

例如，某个 CTA 等待输出投影的权重时，较晚到达的 HBF 页会推迟依赖它的乘加和后续发读。其他 CTA 在此期间可能先访问 L2，因此改变供数路径也可能改变缓存命中和请求排队顺序。

### 同一套硬件上的三条读路径

下表按数据返回 GPU 的方向列出冷读路径。三条路径共用 GPU、L2 和返回资源，可以在同一次前向中按对象混用。

| 放置方式 | L2 缺失后从哪里取数 | 下一次访问能复用什么 |
| --- | --- | --- |
| `local` | 本地 HBM → L2 → GPU | 仍驻留在 L2 的数据。所有对象均在本地且关闭 HBF 写回时构成 HBM-only 基线 |
| `direct` | HBF → 回传链路 → LHB SRAM → L2 → GPU | LHB 中仍驻留的页。该页无需先写入 HBM |
| `staged` | HBF → 回传链路 → RX 缓冲 → HBM 副本 → L2 → GPU | 已发布的 HBM 副本。填充写入和后续读取都与 GPU 本地访存竞争 HBM |

L2 按 32 B 扇区跟踪有效和脏数据。HBF 按对齐的 4 KiB 页传输。例如，GPU 只需要 128 B 时，首次缺失也可能触发一次 4 KiB 读。后续请求若命中 LHB 或 HBM 副本，就能省去这次设备读取。

## 快速开始

### 只检查 IR 前端

在仓库根目录运行以下命令。只需要 Python 3.10+ 和 NumPy，无需 GPU、Docker、HBF SDK 或实采包。测试覆盖地址边界、操作依赖和跨内核数据可见性。

~~~bash
python3 -B -m unittest discover -s tests/v5ir -p 'test_frontend.py' -k Semantics -v
~~~

### 准备完整回放环境

完整回放使用 Linux x86-64、C++17、SystemC 2.3.4、SSN HBF SDK 0.2.0 和本地 Docker。仓库提供模拟器、配置和 hisim 补丁。SDK、模型、实采数据和对应编译产物需要另行准备。下列变量使用本机绝对路径。

| 环境变量 | 内容 |
| --- | --- |
| `HBF_SDK_ROOT`、`HBF_SYSTEMC_ROOT` | 各自的安装目录，含头文件和 `lib/libssn_hbf.a`、`lib/libsystemc.so` |
| `HBF_HISIM_ROOT` | 用于 hisim 的独立 SGLang 工作目录，版本由 [base-revision](hisim/base-revision) 指定 |
| `HBF_MODEL_DIR`、`HBF_DOCKER_VENV` | 本地 Qwen3-8B 模型目录、兼容运行镜像的 Python 3.12 虚拟环境。需要 PyTorch、SGLang 依赖与 pyelftools。可用 `HBF_ELFTOOLS_DIR` 指向外部 elftools 包目录 |
| `V5_A100` | 含 `t512`、`t1024`、`t2048` 的 A100 捕获包，含启动图、输入及实采运行记录 |
| `V5_OUT`、`V5_PLANS` | 前者含 `compiler/` 下的编译产物，后者直接指向配套的 GEMM、Split-K 和 Decode 计划目录 |
| `V5_DYNAMIC` | 多请求样例使用的批次 IR 根目录，含 `batch.json` 及匹配的分支 |
| `HBF_BUILD_DIR`、`V5_WORKER` | 本地构建目录和生成的 Worker 绝对路径，见下方命令 |

### 构建 Worker

<details>
<summary>首次使用时，如何获取匹配的 SGLang 源码？</summary>

将 `HBF_HISIM_ROOT` 指向一个新目录，在本仓库根目录执行以下命令。

~~~bash
git init "$HBF_HISIM_ROOT"
git -C "$HBF_HISIM_ROOT" fetch --depth=1 --filter=blob:none \
    https://github.com/sgl-project/sglang.git "$(cat hisim/base-revision)"
git -C "$HBF_HISIM_ROOT" checkout --detach FETCH_HEAD
~~~

</details>

[prepare.sh](hisim/prepare.sh) 在上述专用目录中应用基础补丁。已准备好 v4 hisim 时可以跳过这一行。每次启动时，[启动脚本](run_v5_hisim.sh)会复制独立的 Python 包并应用 [v5 补丁](hisim/v5.patch)，在离线容器中运行。请提前缓存脚本指定的镜像，或设置兼容的 `HBF_DOCKER_IMAGE`。

~~~bash
bash hisim/prepare.sh "$HBF_HISIM_ROOT"
export HBF_BUILD_DIR="$PWD/build"
bash build.sh --v5
export V5_WORKER="$HBF_BUILD_DIR/hbf_v5_replay"
export OUT="${OUT:-$PWD/results/v5-quickstart}"
~~~

## 三条路径对照

先用单层、7 个输入 token 和两步 Decode 跑一个小实验。只切换第一层输出投影权重 `L0.oproj` 的位置，其余对象保持在 HBM。该权重为 4,096 × 4,096 个 BF16 元素，恰好占 32 MiB。每次运行都需要新的输出子目录，重复实验时请更换 `OUT`。

~~~bash
mkdir -p "$OUT"
for path in local direct staged; do
    printf '{"L0.oproj":"%s"}\n' "$path" > "$OUT/$path.json"
    bash run_v5_hisim.sh "$OUT/$path" --tokens 7 --layers 1 --decode-steps 2 \
        --kernel-policy dag --chunk-size 64 --capacity-mib 32 \
        --dirty-ways 8 --stack-layout sm --placement "$OUT/$path.json"
done
~~~

下面的脚本读取三份设备回执，按 Prefill、第一次 Decode、第二次 Decode 的顺序打印 HBF 读页数。

~~~bash
python3 - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

for route in ("local", "direct", "staged"):
    run = Path(sys.argv[1]) / route / "run"
    assert (run / "request.json").is_file(), f"{route} 未完成"
    result = json.loads((run / "device/result.json").read_text())
    pages = [s["hbf_read_B"] // 4096 for s in result["steps"]]
    print(route, pages, f'{result["final_fs"] / 1e12:.3f} ms')
PY
~~~

**先核对页数，再比较时间。** 这份权重占 8,192 个 4 KiB 页。容量为 32 MiB 时，Prefill 读入全部权重，两步 Decode 都能复用。将 `--capacity-mib` 改为 `16` 并换一个输出目录，可以观察容量不足时的重复回载。

| 配置 | Prefill 读页数 | Decode 1 读页数 | Decode 2 读页数 |
| --- | ---: | ---: | ---: |
| Local | 0 | 0 | 0 |
| Direct，32 MiB LHB | 8,192 | 0 | 0 |
| Staged，32 MiB HBM 副本 | 8,192 | 0 | 0 |
| Direct，16 MiB LHB | 63,018 | 8,552 | 10,417 |
| Staged，16 MiB HBM 副本 | 66,068 | 8,515 | 8,445 |

表中统计 HBF 物理读请求，同一页被逐出后再次加载会重复计数。这组结果说明容量会影响回载次数。两条路径即使读取相同页数，也会占用不同的回传和存储资源。相同容量的 SRAM 与 HBM 副本成本也不同。

## 多请求与写回

**静态放置和在线 KV 分开配置。** `--placement` 接收 JSON，层号从 0 开始。`L0.qkv`、`L0.oproj`、`L0.gate_up`、`L0.down` 表示权重，`L0.kv` 仅指 `--prefix-json` 提供的只读共享前缀。未指定的对象默认放在 HBM。新生成的 KV 先写入本地，后续行为由 `--kv-writeback` 决定。

| 模式 | 本次前向 | 后续前向读取历史 KV |
| --- | --- | --- |
| `off`（默认） | 保留本地 KV | 本地 HBM |
| `save` | 额外保存一份到 HBF | 本地 HBM |
| `direct` | 保存到 HBF 并发布 | 经 LHB 回读 |
| `staged` | 保存到 HBF 并发布 | 经 HBM 副本回读 |

开启写回时，每页都要等生产者写完，且对应的脏数据已写回 HBM，才能从 HBM 读出整页并经 TX 缓冲提交给 SDK。模型假设写确认（ACK）后设备可读。该批所有应写页均获确认后，模拟器统一发布新的 KV 映射。`--kv-async` 允许写入与当前前向的后续计算重叠。`--kv-offload` 仅适用于 `direct` 和 `staged`，在当前步消费结束且保存成功后释放对应的本地空间。

下面的[请求列表](configs/v5/requests.dynamic.json)包含 5 个请求。`--mixed-chunk` 允许将新请求的分块 Prefill 和已有请求的 Decode 放在同一批中。自适应融合批次支持 2～4 个并发席位，需要提供对应批宽的 IR。

~~~bash
bash run_v5_hisim.sh "$OUT/requests" --layers 1 --requests-json configs/v5/requests.dynamic.json \
    --batch-ir "$V5_DYNAMIC" --kernel-policy dag --mixed-chunk --chunk-size 64 \
    --dirty-ways 8 --stack-layout sm --kv-writeback direct --kv-async --kv-offload --tx-pages 2
~~~

## 配置与输出

### 默认硬件配置

[hardware.json](configs/v5/hardware.json) 给出默认值。通过 `--hardware` 传入只含改动字段的 JSON 即可覆盖。下表中的带宽是模拟器的服务参数。

| 组件 | 关键参数 | 模拟的问题 |
| --- | --- | --- |
| GPU | 108 个 SM，1.41 GHz | CTA 驻留、计算端口、访存发射和数据等待 |
| L2 | 40 MiB，16 路，2 个分区、80 个 Slice | XOR 映射、LRU 替换、缺失合并和分片返回 |
| HBM | 80 GiB，8 组，共 1,766 GB/s | 本地读写与副本搬运共用带宽，读写方向切换需要时间 |
| GPU 返回通路 | 2,800 GB/s，10 ns | 数据返回 GPU 时的共享资源竞争 |
| HBF 设备与回传 | 读写共享 32 个事务额度，读回传 1,527.8 GB/s、20 ns | 设备内部时序由 SDK 给出。外部读回传单独计时 |
| LHB、RX 和 TX | LHB 32 MiB，RX 128 KiB，开启写回时 TX 默认 32 页 | LHB 与 TX 共享 SRAM 服务，RX 有独立端口。LHB 和 RX 的速率均为 3,000 GB/s |

### 常用选项

- **缓存容量。** `--lhb-mib` 和 `--replica-mib` 分别设置 Direct 的 LHB 容量与 Staged 的 HBM 副本预算。`--capacity-mib` 同时设置两者，默认各 32 MiB。
- **内核并发。** 默认按 `serial` 串行执行。`--kernel-policy dag` 按流、事件和地址依赖调度，可通过 `--kernel-streams` 传入[流配置](configs/v5/streams.example.json)。在线 KV 按实际访问的 2 KiB 行检查冲突，同一页的两行可以独立使用。写回整页要等该页所有生产者完成。
- **容量准入。** 连续槽位在同一次前向内可以共页，跨前向的两次半页写入分别计费。请求交错顺序未知时使用保守上界。同步追加写空间紧张时，请求可能依次运行。
- **工作区。** 同一执行流的临时张量跨层复用，Down 输出使用两块空间交替存放。默认按输入形状、栈和控制区估算工作区，`--workspace-mib` 可指定上限。
- **输入形状。** 实采输入长度为 512、1,024、2,048 token。其他长度可用 `--adaptive-ir` 推断受支持的形状，`--chunk-size` 自动启用该选项。每次前向最多 2,048 个查询行。

### 读懂一次运行

每次运行的输出都在传给 `run_v5_hisim.sh` 的目录下。先检查请求是否完成，再看设备时间、流量和容量。下表中未标目录的文件都位于 `run/device/`。

| 文件 | 重点字段与用途 |
| --- | --- |
| `run/request.json`、`run/metrics.json` | 核对请求回执和 `v5.retired`。多请求共用的批次流量只统计一次 |
| `config.json`、`allocations.json` | 核对生效的硬件参数和对象地址 |
| `result.json` | `steps` 逐次记录前向。`final_fs` 是设备结束时刻，`wall_s` 是主机运行耗时。1 ms 等于 10¹² fs |
| `summary.csv`、`timeline.csv` | 对照每个执行窗口的计数、起止与排空时刻。并发内核直接相加会重复计算重叠部分 |
| `memory.json`、`capacity.csv` | `workspace_B` 是本次前向实际分配的临时空间，`workspace_reused_B` 是累计复用字节数。另查缓冲区峰值和逐出 |
| `kv_pages.csv`、`kv_release.csv` | 开启写回后核对提交、ACK 和发布时间。开启异步或卸载管理后可查退出回收 |

跨路径比较请用 `physical_hbm_read_B` 和 `physical_hbm_write_B`。物理读量包含本地读、Staged 副本读和 KV 写回源页读，物理写量包含本地写回和副本填充。原始 `hbm_read_B`、`hbm_write_B` 只计本地部分。

## 验证范围

以下命令使用捕获的输入和输出 token，回放完整 36 层。`--decode-steps 2` 表示 Prefill 生成第一个输出后再执行两步 Decode。要缩短检查时间，可改为 `--layers 2`。缩层回放仍包含输入与输出头，不能按层数等比外推。

~~~bash
bash run_v5_hisim.sh "$OUT/matched" --tokens 512 --layers 36 --decode-steps 2 \
    --recorded-outputs --dirty-ways 8 --stack-layout sm
~~~

本轮 HBM-only 验证使用已有的三次 A100 PCIe 实测作为对照。`--dirty-ways 8` 和 `--stack-layout sm` 是这次对照显式选择的参数，命令行默认值分别为 `0` 和 `cta`。

| 阶段 | A100 设备活动时间 | 模拟设备时间 | 时延偏差 | HBM 读量偏差 | HBM 写量偏差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 36.077 ms | 36.674 ms | +1.65% | −0.62% | −1.49% |
| 两步 Decode | 21.839 ms | 21.039 ms | −3.67% | −0.01% | −20.38% |
| 整请求 | 57.911 ms | 57.712 ms | −0.34% | −0.24% | −1.67% |

各阶段和整请求分别在每次重复内汇总，再取中位数。时间对照使用设备活动区间的并集，不含 Host 提交空隙和网络开销。偏差以实测为分母。Decode 写量只占整请求实测写量的约 1%，因此需要单独看这一项。

这组数据只覆盖指定工作负载。Hybrid 可用于比较路径、容量和排队趋势。HBF 绝对时延、长上下文和多请求精度仍需独立验证。

## 代码导航

| 想了解的部分 | 入口 |
| --- | --- |
| hisim 如何发起一次前向 | [启动参数](v5ir/run_hisim.py) · [预测接口](v5ir/hisim_predictor.py) · [多请求调度](v5ir/batch_requests.py) |
| 如何生成和检查统一 IR | [IR 定义](v5ir/ir.py) · [Triton](v5ir/triton.py) · [TileLang](v5ir/tilelang.py) · [地址与依赖检查](v5ir/checker.py) |
| 如何构造前向图和绑定数据 | [前向](v5ir/forward.py) · [层内算子](v5ir/qwen_layer.py) · [依赖图](v5ir/dependencies.py) · [容量准入](v5ir/admission.py) |
| GPU 如何推进计算与访存 | [设备会话](v5ir/live.py) · [Worker](src/v5_replay.cpp) · [计算流水](src/v5_pipeline.hpp) · [L2](src/gpu_l2.hpp) |
| 如何处理 HBF 数据 | [混合存储](src/memory.cpp) · [SystemC 适配](src/systemc_device.cpp) · [KV 写回与回收](src/v5_kv_writeback.hpp) |

完整测试入口为 `python3 -B -m unittest discover -s tests/v5ir -v`。部分[测试](tests/v5ir/)依赖实采包、Worker 或额外的批次输入，请检查日志中的跳过项。

## 历史版本

<details>
<summary>展开 v4 的依赖、只读运行与回归说明</summary>


v4 是 HBM＋HBF 混合架构模拟器。hisim 负责请求调度，把 Prefill、Decode、实际 KV 槽位和 token 传给 C++ Worker。Worker 推进 GPU 算子、L2、HBM 和 HBF 供数事件，再把本步完成时间返回 hisim。HBF 设备内部时序使用合作方 SDK。

| 路径 | 数据流 |
| --- | --- |
| HBM-only | GPU 访问本地 HBM，作为对照基线 |
| Staged | HBF 冷页经外部回传和 RX 进入 HBM 副本，再由 GPU 读取 |
| Direct | HBF 冷页经外部回传进入 LHB，再由 GPU 读取 |

v4 的验证范围为单卡 Qwen3-8B BF16、单请求和 HBF 只读供数。在线 KV、激活和中间结果写入本地 HBM。独立页写回基准可测量 HBF 写入时序，见[写回说明](src/writeback/README.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/` | GPU 执行、L2、HBM、Hybrid 供数、SystemC 适配和事件引擎 |
| `runtime/` | 与 Worker 配套的 Python 前向图、协议适配和头文件 |
| `hisim/` | 上游版本、v4 补丁及应用脚本 |
| `configs/v4/` | 共享硬件、读路径参数和算子配置 |
| `run_v4.sh`、`build.sh` | 准备 hisim、构建 Worker、执行主机或 Docker 联调 |
| `scripts/`、`tests/` | 联调输入生成、结果核验和组件回归 |

历史 v3 回放及采集方法见[原版 README](https://github.com/LOGIC0822/HBF-simulator/blob/ba98c2b65f5ce0fc06114c1dc5c061594ede98a1/README.md)。

## 准备依赖

原生构建使用 Linux x86-64、C++17、Python 3.10+、SystemC 2.3.4 和 SSN HBF SDK 0.2.0。Docker 联调使用与固定 SGLang 镜像兼容的 Python 环境。运行在 CPU 上，模型以 dummy 模式加载。

| 变量 | 指向 |
| --- | --- |
| `HBF_HISIM_ROOT` | 应用 v4 补丁后的 hisim 检出，基准修订见 [base-revision](hisim/base-revision) |
| `HBF_SDK_ROOT` | 从合作方渠道取得的 SDK，包含 `include/` 和 `lib/libssn_hbf.a` |
| `HBF_SYSTEMC_ROOT` | SystemC 安装，包含 `include/systemc` 和 `lib/libsystemc.so` |
| `HBF_REPLAY_INPUT_ROOT` | 由实验工作区提供的回放输入包，包含稠密内核布局、QKV 指令与编译产物、GPU 参数。匹配的 2K Attention 轨迹存在时启用轨迹回放 |
| `HBF_MODEL_DIR` | Docker 联调用的本地 Qwen3-8B 模型目录 |
| `HBF_DOCKER_VENV` | 兼容镜像 Python 3.12 的本地虚拟环境。环境需能导入 PyTorch、SGLang 运行依赖与 `elftools`。若 `elftools` 由外部环境提供，可设置 `HBF_ELFTOOLS_DIR` |
| `HBF_BUILD_DIR` | 可选。Worker 与构建清单目录，默认仓库下的 `build/` |

回放输入包保留采集时的数据布局，并通过显式根目录定位。运行还需单独传入支持请求服务的 Qwen3-8B 捕获图 JSON。其 `prefill` 和 `decode` 包含配对形状，节点含 Grid、Block、资源占用和派发时间。所需输入文件见[回放输入说明](runtime/README.md)。SDK、权重、捕获数据、轨迹和实验产物通过各自渠道提供。

将表中的路径变量设为本机目录。以下命令在新目录取得固定的 hisim 上游提交。已有同一修订的干净检出可从 `prepare-hisim` 开始。

~~~bash
git init "$HBF_HISIM_ROOT"
git -C "$HBF_HISIM_ROOT" fetch --depth=1 --filter=blob:none \
    https://github.com/sgl-project/sglang.git "$(cat hisim/base-revision)"
git -C "$HBF_HISIM_ROOT" checkout --detach FETCH_HEAD
bash run_v4.sh prepare-hisim "$HBF_HISIM_ROOT"
bash run_v4.sh build
~~~

构建生成 Worker 和输入哈希清单。启动器校验二进制、编译源码、Python 适配和链接库。更换构建输入或移动依赖后应重新构建。Docker 运行前需缓存 [run_v4.sh](run_v4.sh) 中固定的镜像。也可将 `HBF_DOCKER_IMAGE` 指向本机已有的兼容镜像。

## 运行与检查

先用已有的 512 token、36 层捕获图生成短联调输入。缩减图保留每层 QKV、KV、Attention 和首层 FFN。三条路由使用相同的 1 token 前缀与新输入。输出目录应为新目录。

~~~bash
out="$PWD/results/v4-check"
python3 -B scripts/make_smoke_inputs.py "$CAPTURED_WORKLOAD" "$out/inputs"
for route in hbm staged direct; do
    bash run_v4.sh docker "$out/$route" \
        --prefill-tokens 8 --decode-steps 1 \
        --captured-workload "$out/inputs/capture.json" \
        --read-options "$out/inputs/$route.json" --readonly-prefix smoke
done
python3 -B scripts/check_smoke.py "$out"
~~~

本机 Python 环境具备相同依赖时，可用 `bash run_v4.sh hisim --model "$HBF_MODEL_DIR" --output OUTPUT` 加同一组请求参数。完整回放传入完整捕获图。默认模拟 512 token Prefill 和两步 Decode，共产生三个输出 token。设备时间由 Worker 计量。

| 输出 | 怎么用 |
| --- | --- |
| `hybrid_v4_profile.json`、`hybrid_v4_read.json` | 核对 Worker 哈希、v4 配置、路由和实际传入的端口 |
| `hybrid_whitebox_batches.jsonl`、`request.json` | 核对请求、阶段时间、HBF 页数和前端完成状态 |
| `hybrid-whitebox/epoch-0/model_nodes.csv`、`memory_usage.json` | 查逐节点耗时、L2/HBM 计数及实际生效的资源约束 |
| `hybrid-whitebox/epoch-0/sdk_pages.csv`、`gpu_cta.csv` | 对账 SDK 接受与完成，核对 CTA 和 Attention 执行事件 |

### 本次版本的参数与验证口径

共享硬件配置使用 40 MiB XOR Slice L2、1,766 GB/s 快速分组 HBM 和 2,800 GB/s 共享 GPU Return。默认 GPU Return 传播为 10 ns，最多 128 个在途。HBF 外层按 4 KiB 页提交，设备外层额度为 32。算子配置使用 Prefill K16、Decode Gate/Up Group 流水、Down CTA 和 Decode Attention 分片计算。[硬件配置](configs/v4/hardware.json) · [算子配置](configs/v4/operators.json)

此前冻结参数下的 512 token、36 层离线对照覆盖 1,519 个节点。模拟设备服务为 62.06 ms，A100 为 58.11 ms，误差 +6.79%。该结果使用固定输入和设备计时窗口。v4 的 Docker CPU 短联调三条路径均完成 Prefill 和 Decode。HBM-only 的 HBF 页读为 0，Staged 与 Direct 各完成 36 个 4 KiB 页读，下一步 Decode 复用已有数据。三条路径的 Worker 账本均记录 GPU Return 为 2,800 GB/s。

组件测试可以独立构建和运行。

~~~bash
bash run_v4.sh build --test-l2
build/test_l2_storage
bash run_v4.sh build --test-contracts
for case in time fragments mask cancel failure busy sdk; do
    build/test_memory_contracts "$case"
done
bash run_v4.sh build --test-gpu
mkdir -p "$out/component"
for case in return l2-partial l2-cancel-real-staged l2-cancel-real-direct hbm-staged cta sdk; do
    build/test_gpu_execution "$case" "$out/component/$case.csv"
done
~~~

如设置了 `HBF_BUILD_DIR`，从该目录启动这些回归程序。

</details>
