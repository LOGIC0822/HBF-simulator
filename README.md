# v3 HBM 回放修正

这份代码用 v3 模拟器回放 Qwen3-8B 的 LongBench 请求，补齐 Prefill 各层的 QKV 和输出投影读取，并用 A100 探针的读速率校准 Decode 的 Gate/Up 和 Down。原实验的对比数据和结论见 [REPORT.md](REPORT.md)。报告里的历史采集路径对应原实验工作区。

| 路径 | 用途 |
|---|---|
| `src/` | C++ 回放、HBM/L2 模型和 CUDA 读带宽探针 |
| `src/writeback/` | HBF 通用页写回接口说明、独立写回基准 |
| `build.sh`、`run.py` | 编译回放程序和运行实验 |
| `a100-prefetch/timings.csv` | `coverage-profile` 读取的 A100 校准样本 |
| `capture_4k.sh`、`score_*.py` | 采集和比较 4K 硬件计数及时间线 |
| `build/`、`runs/` | 本地编译产物和新回放结果 |

## 环境和外部文件

回放在 Linux x86-64 上通过 CPU 运行。需要 Python 3.10 或更高版本、支持 C++17 的编译器、GNU `time`、SystemC 2.3.4 和兼容的 SSN HBF SDK 0.2.0。重新采集 A100 数据另需 CUDA、相应的 Nsight 工具和原实验的 Docker 环境。

当前回放需要原 v3 基线的头文件和采集输入。默认从本项目的父目录寻找下列项目。本机的复制版本可以直接从 `/home/ms-admin/workspace1/yiming` 读取依赖。也可以设置 `V3_DEPENDENCY_ROOT` 指向包含这三个项目的目录。原基线的部分采集配置使用绝对路径，换机器时需按基线配置准备对应目录。

| 本地位置 | 所需内容 |
|---|---|
| `../v3-chain-optimization-20261203/` | `native/`、`gpu_simulator/`、`run.py`，以及 `runs/wave-weights/{2048,4096}/wave-weights/` 下的 `read.json` 和 `model_nodes.csv` |
| `../v3-read-accuracy-20261203/runs/attention/` | 2K 回放的 `first-wave-partitions.txt` |
| `../hbf-cosim-v3-latest/verification/` | `oproj-diagnosis/config/prompt-{2048,4096}.json` 和 `accuracy-optimization/gpu/` 下的原请求记录 |

构建脚本使用基线工作区 `/home/ms-admin/workspace/xinhaozhao/ali`。在该目录下准备以下文件。

| 相对基线工作区的路径 | 所需内容 |
|---|---|
| `results/qwen3-v3-operator-optimization-20261201/` | `config/captured.json` |
| `results/qwen3-attention-physical-l2-20261130/deps/systemc-install/` | `include/systemc` 和 `lib/libsystemc.so` |
| `sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830/` | 从授权渠道取得的 SDK，构建时链接 `lib/libssn_hbf.a` |
| `results/hbf-cosim-v2-longbench-hbm-20261127/evidence/` | v3 基线引用的预测参数、权重布局等输入 |
| `results/qwen3-attention-trace-driven-20261130/demand/2048/template.bin` | 2K 注意力访存轨迹 |

SDK、模型权重和完整采集文件留在本地工作区。仓库随附的 `timings.csv` 只含读带宽探针的数值。可以用 `SYSTEMC_ROOT` 和 `HBF_SDK_ROOT` 指定本机的安装路径。

## 编译和运行

进入本项目目录，先用 2K 输入验证第 0 层。每次运行都生成一个新的输出目录。

```bash
bash build.sh --probe
out="runs/coverage-profile-smoke-$(date +%s%N)"
python3 -B run.py "$out" --length 2048 --modes coverage-profile --last-layer 0
```

结果位于 `$out/2048/coverage-profile/`。先看 `result.json` 里的模拟耗时和 HBM 读写量，逐算子结果在 `model_nodes.csv`，进程用时和内存记录在 `process.time`。

完整回放 2K 和 4K 请求。

```bash
bash build.sh
out="runs/coverage-profile-full-$(date +%s%N)"
python3 -B run.py "$out" --length 2048 4096 --modes coverage-profile
```

输出位于 `$out/{2048,4096}/coverage-profile/`。完整回放通常需要几十分钟。

## HBF 写回

[写回说明](src/writeback/README.md)包含直接调用 `Memory::writeback_page()` 和页清单基准的用法。内存模型与 SystemC 适配器从本仓库一同编译。启用写回时，调用方配置 TX 容量并显式提交页写请求。现有 `run.py --modes coverage-profile` 仍执行原来的 HBM 回放。

用与回放程序相同的 SDK 适配器验证直接写回及读回。

```bash
bash build.sh --test-writeback
build/test_hbf_writeback_sdk sram
build/test_hbf_writeback_sdk hbm
```
