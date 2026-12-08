# HBF Simulator v4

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
