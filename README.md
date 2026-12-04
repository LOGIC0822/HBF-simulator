# v3 HBM 回放修正

这份代码用 v3 模拟器回放 Qwen3-8B 的 LongBench 请求，补齐 Prefill 各层的 QKV 和输出投影读取，并用 A100 探针的读速率校准 Decode 的 Gate/Up 和 Down。原实验的对比数据和结论见 [REPORT.md](REPORT.md)。报告里的历史采集路径对应原实验工作区。

| 路径 | 用途 |
|---|---|
| `src/` | C++ 回放、HBM/L2 模型和 CUDA 读带宽探针 |
| `build.sh`、`run.py` | 编译回放程序和运行实验 |
| `a100-prefetch/timings.csv` | `coverage-profile` 读取的 A100 校准样本 |
| `capture_4k.sh`、`score_*.py` | 采集和比较 4K 硬件计数及时间线 |
| `build/`、`runs/` | 本地编译产物和新回放结果 |

## 环境和外部文件

回放在 Linux x86-64 上通过 CPU 运行。需要 Python 3.10 或更高版本、支持 C++17 的编译器、GNU `time`、SystemC 2.3.4 和兼容的 SSN HBF SDK 0.2.0。重新采集 A100 数据另需 CUDA、相应的 Nsight 工具和原实验的 Docker 环境。

当前回放需要原 v3 基线的头文件、静态库和采集输入。把本项目检出在与下列工作区目录相同的父目录中。原基线和部分采集配置使用绝对路径，换机器时需按基线的配置准备对应目录。

| 本地位置 | 所需内容 |
|---|---|
| `../v3-chain-optimization-20261203/` | `native/`、`gpu_simulator/`、`run.py`，以及 `runs/wave-weights/{2048,4096}/wave-weights/` 下的 `read.json` 和 `model_nodes.csv` |
| `../v3-read-accuracy-20261203/runs/attention/` | 2K 回放的 `first-wave-partitions.txt` |
| `../hbf-cosim-v3-latest/verification/` | `oproj-diagnosis/config/prompt-{2048,4096}.json` 和 `accuracy-optimization/gpu/` 下的原请求记录 |

构建脚本使用基线工作区 `/home/ms-admin/workspace/xinhaozhao/ali`。在该目录下准备以下文件。

| 相对基线工作区的路径 | 所需内容 |
|---|---|
| `results/qwen3-v3-operator-optimization-20261201/` | `config/captured.json` 和 `build/native/libhbf_hybrid{,_systemc}.a` |
| `results/qwen3-attention-physical-l2-20261130/deps/systemc-install/` | `include/systemc` 和 `lib/libsystemc.so` |
| `sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830/` | 从授权渠道取得的 SDK，构建时链接 `lib/libssn_hbf.a` |
| `results/hbf-cosim-v2-longbench-hbm-20261127/evidence/` | v3 基线引用的预测参数、权重布局等输入 |
| `results/qwen3-attention-trace-driven-20261130/demand/2048/template.bin` | 2K 注意力访存轨迹 |

SDK、模型权重和完整采集文件留在本地工作区。仓库随附的 `timings.csv` 只含读带宽探针的数值。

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
