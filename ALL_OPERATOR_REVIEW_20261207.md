# Qwen3-8B 全算子回放审查

本轮以 `yiming` 的 QK Norm、RoPE 和 32 B 回填修正版为基线。使用 A100 80 GB PCIe 上的 LongBench SAMSum 2,048 token + 4 步 Decode 和 PassageRetrieval-zh 4,096 token + 2 步 Decode。覆盖两阶段的层内算子，以及 Embedding、末端 RMSNorm、LM Head、logits 后处理、准备 kernel 和 CUDA 拷贝及清零。各组沿用同一时钟、L2 容量、HBM 和 GPU 返回带宽。 [上轮基准](OPERATOR_HBM_VALIDATION_20261207.md)

**全算子审查已覆盖 53 类。** 来源明确的改动在两档前缀上逐项消融。组合跑完两条完整请求。2K + 4 的端到端时延 MAPE 为 **2.80% → 2.78%**，读量 MAPE 为 **2.42% → 2.51%**。4K + 2 的端到端时延 MAPE 为 **6.71% → 6.69%**，读量 MAPE 为 **2.60% → 2.61%**。前置拷贝和 Decode 索引生成的改善最稳定。RMSNorm 原地回放和 SiLU 分块对个别算子的收益与代价见表。

## 实机覆盖

Nsight Compute 在两条输入上采集 Prefill、首步及末步 Decode。选中第 0、1 层和模型层外的 kernel，其它层照常执行。以请求标识、输出 token、kernel 名、grid、block 和启动次序匹配。每个所选 launch 重复五次，共 **1,160 条样本**，覆盖 **50 个阶段与算子组合**。另外三类是 D2D 拷贝、Prefill Down 的清零和 Decode Gate/Up 的清零。它们的 API 字节及执行时间由 Nsight Systems 轨迹配对，缺少逐 API 的 DRAM 计数。全部 53 类均有时延对照。未配对的 DRAM 值或读量为零的分母在误差表里留空。 [NVIDIA Nsight Compute NVTX 与应用重放](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) · [硬件样本](runs/all-operators-20261207-012854/final/a100_pairs.csv)

本轮与历史实机基准的 A100 型号、驱动、PyTorch 版本、CUDA 版本及 SGLang 源码提交一致。GPU 计数、CUDA Event 和 Nsight Systems 的采集进程各自运行，保留原配对口径。SGLang 提交为 `d39bf843c`，包版本字符串中的构建日期后缀不同。 [实机对应 SGLang 提交](https://github.com/sgl-project/sglang/commit/d39bf843c)

新增硬件计数也揭示了归因问题。例如 2K 的部分标量 CUB 扫描窗口记录了约 23 KB DRAM 读，逻辑输入远小于该计数。计数给出该 kernel 执行窗口内观测到的流量。缓存和临时区的逐地址归因仍需独立证据。这些计数用于对照，所有模型字节仍由各自的地址或张量形状产生。

## 源码核对和改动

| 范围 | 核对及本轮改动 |
| --- | --- |
| 索引生成 | 旧基线只计 `create_flashinfer_kv_indices_triton` 的进入开销。新增源码对应的元数据读取、INT32 源槽表、INT64 目标索引和先读后写的 512 项块。普通 Prefill 为既有前缀生成索引，首段无前缀时只读元数据。Decode 根据完整有效上下文生成索引。初次候选把当前 Prefill token 也计入前缀，已纠正，其近似实测的读量作废。 [SGLang Triton 前向元数据](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/srt/layers/attention/triton_backend.py) · [索引内核](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/kernels/ops/attention/kv_indices.py) |
| Embedding、Logit Gather | index 到达后再发所选 BF16 行的读取。Embedding 保留独立组重叠。末端 gather 消费 `cumsum(extend_seq_lens) - 1` 产生的索引。 [PyTorch CUDA 索引](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/IndexKernel.cu) · [SGLang LogitsProcessor](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/srt/layers/logits_processor.py) |
| RMSNorm、QKV、输出投影、Gate/Up、Down、LM Head | 首层 norm 另分输出，融合 norm 将输出和 residual 各写回原地址。QKV 消费归一化的 Down 输出，Gate/Up 消费归一化的输出投影，最后的 norm 原地更新，随后由 Logit Gather 或 LM Head 消费。两档输入各抽取 Prefill、首末 Decode 的 ATen 张量地址，每次核对了 35 处 Down→下一层 QKV 和 36 处输出投影→Gate/Up 地址一致。原有 GEMM 算术和供数配置作为共同条件。 [SGLang RMSNorm](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/srt/layers/layernorm.py) · [地址核对](runs/all-operators-20261207-012854/verified-operands/norm_aliases.csv) |
| SiLU | 按捕获的 grid、block 和源码中的 16 B 向量，把每波输出元素映射到同一 token 对应的 Gate 与 Up 两个分块。保留末波实际范围，计算预算沿用白盒模型。 [SGLang SiLU kernel](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/kernels/jit/csrc/elementwise/activation.cuh) |
| QK Norm、RoPE、KV 写入、K/V 打包、Prefill 和 Decode Attention | 沿用已经核验的 QK Norm 迭代及 FP32 RoPE 表，并试验让 Decode Attention 从索引任务生成的槽表供数。KV 写入、打包、Attention 归约的缓存驻留继续用实测检查。上一轮的整体写回、打包波次和归约缓冲布局消融给出了负结果。 [上一轮消融](OPERATOR_HBM_VALIDATION_20261207.md#2-算子-ab-与实机读量缺口) |
| CUB 扫描、赋值、类型转换及 `get_num_kv_splits_triton` | ATen 实采的 `cumsum` 都只处理一个元素，Prefill 将 INT32 扫成 INT64，Decode 为 INT64→INT64。单块 CUB 候选按源码初始化 33 个 16 B 状态描述符，第一块同时是末块，不读前序块。这一消融的准备 kernel 仍用原来的进入预算。Decode split 元数据按 Triton 源码读取 INT64 序列长度，更新两个 INT32 结果，并与两阶段 Attention 相连。这两项只做前缀消融。小型赋值仍共用进入预算。 [NVIDIA CCCL CUB tile 状态](https://github.com/NVIDIA/cccl/blob/main/cub/cub/agent/single_pass_scan_operators.cuh) · [类型采集](runs/all-operators-20261207-012854/verified-operands/cumsum_dtypes.csv) |
| `_small_copy_kernel`、D2D 拷贝和 Split-K 清零 | SGLang 的多张量拷贝按实采的三个连续 token 数组和两个标量回放，均为 64 位。每 CTA 按源码处理至多 256 个位置，读完对应源再写目的。CUDA API 拷贝、清零沿用轨迹的应用字节和 GPU 时间。 [SGLang 小拷贝内核](https://github.com/sgl-project/sglang/blob/d39bf843c/python/sglang/kernels/ops/memory/small_copy.py) · [实采字节](runs/all-operators-20261207-012854/verified-operands/input_copy_extents.csv) |

## 前缀消融和全量结果

两档前缀实验取相同的前两层和 Decode 步数。端到端仍以完整 36 层请求评分。完整时延分母沿用无 profiler 的 CUDA Event，算子时延使用 Nsight Systems 时间轴。以下读量 MAPE 只使用非零实机分母。端到端指前向，包含原 eager 提交等待。`summary.csv` 另有纯设备时间和提交等待，均为模拟值。墙钟是本次进程实测，反映整次运行的开销。

| 对照 | 阶段 | 2K 时延 MAPE | 2K 读量 MAPE | 4K 时延 MAPE | 4K 读量 MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| `create_flashinfer_kv_indices_triton` | Prefill | 42.41% → 19.70% | 100.00% → 99.62% | 43.01% → 20.53% | 100.00% → 99.62% |
| `create_flashinfer_kv_indices_triton` | Decode | 79.38% → 62.32% | 100.00% → 51.48% | 85.79% → 71.49% | 100.00% → 34.40% |
| `_small_copy_kernel` | Prefill | 67.49% → 47.29% | 100.00% → 12.21% | 69.15% → 48.82% | 100.00% → 6.64% |
| `_small_copy_kernel` | Decode | 58.37% → 34.19% | 100.00% → 96.62% | 60.07% → 36.87% | 100.00% → 96.47% |
| `norm1` | Prefill | 15.77% → 15.06% | 52.13% → 53.57% | 25.33% → 25.33% | 41.69% → 41.69% |
| `norm1` | Decode | 52.00% → 52.00% | 68.13% → 68.13% | 54.01% → 54.01% | 68.25% → 68.25% |
| `norm2` | Prefill | 24.44% → 23.41% | 10.40% → 12.45% | 20.22% → 20.22% | 0.01% → 0.01% |
| `norm2` | Decode | 55.17% → 55.17% | 61.47% → 61.47% | 57.00% → 57.00% | 61.90% → 61.90% |
| `embedding` | Prefill | 16.91% → 18.37% | 0.12% → 0.12% | 17.25% → 21.08% | 0.65% → 0.25% |
| `embedding` | Decode | 57.28% → 46.80% | 35.88% → 35.88% | 59.92% → 50.08% | 36.00% → 36.00% |
| `activation` | Prefill | 0.43% → 3.35% | 0.83% → 0.83% | 2.01% → 0.68% | 0.01% → 0.01% |
| `activation` | Decode | 39.87% → 39.87% | 100.00% → 100.00% | 42.81% → 42.81% | 100.00% → 100.00% |
| `DeviceScanInitKernel` | Prefill | 39.69% → 28.42% | 100.00% → 100.00% | 40.24% → 29.07% | 100.00% → 100.00% |
| `DeviceScanInitKernel` | Decode | 44.09% → 33.63% | 100.00% → 100.00% | 46.83% → 36.90% | 100.00% → 100.00% |
| `DeviceScanKernel` | Prefill | 60.75% → 42.04% | 100.00% → 99.86% | 61.08% → 42.53% | 100.00% → 99.86% |
| `DeviceScanKernel` | Decode | 64.23% → 48.91% | 100.00% → 99.93% | 66.20% → 50.06% | 100.00% → 99.93% |
| `get_num_kv_splits_triton` | Decode | 71.20% → 54.48% | 100.00% → 99.71% | 72.66% → 56.77% | 100.00% → 99.71% |
| `decode_attention_tiles` | Decode | 8.81% → 8.52% | 0.27% → 0.27% | 9.65% → 9.24% | 0.19% → 0.19% |
| `decode_attention_reduce` | Decode | 12.42% → 7.95% | 100.00% → 100.00% | 16.29% → 12.02% | 100.00% → 100.00% |

| 请求 | 阶段 | 模拟时延（ms） | A100 P50（ms） | 时延 MAPE | HBM 读量 MAPE | 模拟器墙钟（s） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2K + 4 | Prefill | 143.79 → 143.87 | 154.84 | 7.18% → 7.13% | 5.88% → 6.10% | — |
| 2K + 4 | Decode | 149.21 → 149.21 | 146.30 | 2.12% → 2.12% | 0.04% → 0.04% | — |
| 2K + 4 | 整请求 | 293.00 → 293.08 | 301.61 | 2.80% → 2.78% | 2.42% → 2.51% | 894.31 → 838.48 |
| 4K + 2 | Prefill | 297.88 → 297.97 | 333.47 | 10.55% → 10.53% | 3.54% → 3.56% | — |
| 4K + 2 | Decode | 74.66 → 74.66 | 66.24 | 12.56% → 12.56% | 0.04% → 0.04% | — |
| 4K + 2 | 整请求 | 372.55 → 372.63 | 399.67 | 6.71% → 6.69% | 2.60% → 2.61% | 1,673.66 → 1,554.78 |

**完整回放逐算子 MAPE。** 单元格按本轮基线 → 组合修正列出。

| 阶段 | 算子 | 2K 时延 | 2K 读量 | 4K 时延 | 4K 读量 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | `activation` | 0.36% → 4.00% | 0.83% → 0.83% | 1.07% → 0.45% | 0.01% → 0.01% |
| Prefill | `down` | 4.11% → 4.11% | 1.44% → 1.33% | 5.01% → 5.01% | 13.33% → 13.27% |
| Prefill | `embedding` | 16.91% → 17.67% | 0.12% → 0.21% | 17.25% → 20.48% | 0.65% → 0.48% |
| Prefill | `final_norm` | 19.82% → 18.50% | 4.70% → 7.59% | 17.85% → 17.85% | 0.03% → 0.03% |
| Prefill | `gate_up` | 8.02% → 7.98% | 8.34% → 8.54% | 7.72% → 7.72% | 8.03% → 8.03% |
| Prefill | `infrastructure_copy` | 24.77% → 24.77% | — | 23.19% → 23.19% | — |
| Prefill | `DeviceScanInitKernel` | 39.69% → 39.69% | 100.00% → 100.00% | 40.24% → 40.24% | 100.00% → 100.00% |
| Prefill | `DeviceScanKernel` | 60.75% → 60.75% | 100.00% → 100.00% | 61.08% → 61.08% | 100.00% → 100.00% |
| Prefill | `_small_copy_kernel` | 67.49% → 47.29% | 100.00% → 12.21% | 69.15% → 48.82% | 100.00% → 6.64% |
| Prefill | `create_flashinfer_kv_indices_triton` | 42.41% → 19.70% | 100.00% → 99.62% | 43.01% → 20.53% | 100.00% → 99.62% |
| Prefill | `unrolled_elementwise_kernel` | 60.65% → 60.65% | 100.00% → 100.00% | 60.88% → 60.88% | 100.00% → 100.00% |
| Prefill | `kv_pack_k` | 66.79% → 66.79% | 100.00% → 100.00% | 72.18% → 72.18% | 99.13% → 99.13% |
| Prefill | `kv_pack_v` | 69.93% → 69.93% | 100.00% → 100.00% | 66.22% → 66.26% | 67.26% → 67.55% |
| Prefill | `kv_store` | 11.87% → 11.87% | 44.46% → 44.46% | 26.96% → 26.96% | 33.85% → 33.92% |
| Prefill | `logit_cast` | 70.66% → 70.66% | 100.00% → 100.00% | 69.94% → 69.94% | 100.00% → 100.00% |
| Prefill | `logit_gather` | 80.15% → 77.35% | 100.00% → 100.00% | 79.46% → 76.56% | 100.00% → 100.00% |
| Prefill | `logit_meta` | 60.88% → 60.88% | 99.98% → 99.98% | 62.43% → 62.43% | 99.98% → 99.98% |
| Prefill | `logit_scan` | 55.53% → 55.53% | 100.00% → 100.00% | 55.09% → 55.09% | 100.00% → 100.00% |
| Prefill | `logit_scan_init` | 50.16% → 50.16% | 100.00% → 100.00% | 50.99% → 50.99% | 100.00% → 100.00% |
| Prefill | `logit_select_index` | 48.09% → 48.09% | 100.00% → 100.00% | 46.43% → 46.43% | 100.00% → 100.00% |
| Prefill | `logits` | 38.08% → 38.08% | 0.00% → 0.00% | 37.86% → 37.86% | 0.00% → 0.00% |
| Prefill | `norm1` | 21.50% → 20.18% | 52.13% → 53.58% | 18.57% → 18.50% | 41.69% → 38.79% |
| Prefill | `norm2` | 17.04% → 16.04% | 10.40% → 12.45% | 18.05% → 18.05% | 0.01% → 0.01% |
| Prefill | `oproj` | 8.07% → 8.07% | 17.38% → 17.38% | 8.82% → 8.82% | 15.73% → 15.73% |
| Prefill | `prefill_attention` | 17.72% → 17.72% | 18.78% → 18.58% | 17.70% → 17.70% | 17.09% → 17.09% |
| Prefill | `qknorm` | 20.31% → 20.35% | 9.93% → 9.93% | 5.88% → 5.87% | 0.12% → 0.12% |
| Prefill | `qkv` | 8.88% → 8.85% | 6.31% → 6.76% | 9.19% → 9.19% | 4.56% → 4.56% |
| Prefill | `rope` | 30.25% → 30.25% | 41.35% → 41.35% | 29.46% → 29.46% | 37.80% → 37.80% |
| Prefill | `splitk_init:down` | 24.44% → 24.44% | — | — | — |
| Decode | `activation` | 39.39% → 39.39% | 100.00% → 100.00% | 40.95% → 40.95% | 100.00% → 100.00% |
| Decode | `decode_attention_reduce` | 10.60% → 10.60% | 100.00% → 100.00% | 12.96% → 12.96% | 100.00% → 100.00% |
| Decode | `decode_attention_tiles` | 10.88% → 10.88% | 0.15% → 0.15% | 11.03% → 11.03% | 0.17% → 0.17% |
| Decode | `down` | 1.92% → 1.92% | 0.03% → 0.03% | 2.28% → 2.28% | 0.03% → 0.03% |
| Decode | `embedding` | 57.28% → 52.02% | 35.88% → 36.13% | 59.92% → 54.98% | 36.00% → 36.25% |
| Decode | `final_norm` | 53.44% → 53.44% | 74.30% → 74.30% | 54.06% → 54.06% | 74.64% → 74.64% |
| Decode | `gate_up` | 2.09% → 2.09% | 0.03% → 0.03% | 2.58% → 2.58% | 0.04% → 0.04% |
| Decode | `DeviceScanInitKernel` | 44.09% → 44.09% | 100.00% → 100.00% | 46.83% → 46.83% | 100.00% → 100.00% |
| Decode | `DeviceScanKernel` | 64.23% → 64.23% | 100.00% → 100.00% | 66.20% → 66.20% | 100.00% → 100.00% |
| Decode | `_small_copy_kernel` | 58.37% → 34.19% | 100.00% → 96.62% | 60.07% → 36.87% | 100.00% → 96.47% |
| Decode | `create_flashinfer_kv_indices_triton` | 79.38% → 62.32% | 100.00% → 51.48% | 85.79% → 71.49% | 100.00% → 34.40% |
| Decode | `get_num_kv_splits_triton` | 71.20% → 71.20% | 100.00% → 100.00% | 72.66% → 72.66% | 100.00% → 100.00% |
| Decode | `unrolled_elementwise_kernel` | 57.40% → 57.40% | 100.00% → 100.00% | 59.88% → 59.88% | 100.00% → 100.00% |
| Decode | `vectorized_elementwise_kernel` | 45.04% → 45.04% | 100.00% → 100.00% | 47.81% → 47.81% | 100.00% → 100.00% |
| Decode | `kv_store` | 34.22% → 34.22% | 98.81% → 98.81% | 36.27% → 36.27% | 99.59% → 99.59% |
| Decode | `logit_cast` | 66.44% → 66.44% | 100.00% → 100.00% | 67.19% → 67.19% | 100.00% → 100.00% |
| Decode | `logits` | 41.55% → 41.55% | 0.01% → 0.01% | 41.52% → 41.52% | 0.00% → 0.00% |
| Decode | `norm1` | 54.07% → 54.07% | 68.13% → 68.13% | 55.36% → 55.36% | 68.25% → 68.25% |
| Decode | `norm2` | 53.64% → 53.64% | 61.47% → 61.47% | 54.93% → 54.93% | 61.90% → 61.90% |
| Decode | `oproj` | 5.24% → 5.24% | 0.03% → 0.03% | 4.19% → 4.19% | 0.05% → 0.05% |
| Decode | `qknorm` | 34.37% → 34.37% | 92.15% → 92.15% | 36.06% → 36.06% | 92.36% → 92.36% |
| Decode | `qkv` | 18.16% → 18.16% | 0.05% → 0.05% | 17.63% → 17.63% | 0.08% → 0.08% |
| Decode | `rope` | 48.43% → 48.43% | 94.27% → 94.27% | 49.38% → 49.38% | 94.24% → 94.24% |
| Decode | `splitk_init:gate_up` | 7.40% → 7.40% | — | 6.35% → 6.35% | — |

[全量逐节点](runs/all-operators-20261207-012854/final/operator_breakdown.csv) · [逐算子](runs/all-operators-20261207-012854/final/operator_summary.csv) · [前缀消融](runs/all-operators-20261207-012854/final/prefix_pairs.csv) · [端到端](runs/all-operators-20261207-012854/final/summary.csv)

### 部分剩余读量偏差的绝对值

下表在有读计数的相同节点上求和。实机列是各节点的 A100 五次测量中位数之和。KV 打包仍存在 MiB 级漏计。Decode KV 写入和 Attention 归约的接近 100% 误差对应较少字节，但表明小规模元数据、临时区和缓存活动仍需分别核对。

| 算子 | 2K 模拟 / A100（B） | 4K 模拟 / A100（B） |
| --- | ---: | ---: |
| Prefill `kv_pack_k` | 0 / 1,989,632 | 333,824 / 38,205,568 |
| Prefill `kv_pack_v` | 0 / 5,489,408 | 18,840,320 / 58,038,912 |
| Prefill `logit_gather` | 0 / 43,008 | 0 / 43,008 |
| Decode `kv_store` | 192 / 23,168 | 256 / 61,056 |
| Decode `decode_attention_tiles` | 67,256,512 / 67,356,288 | 235,172,096 / 235,569,280 |
| Decode `decode_attention_reduce` | 0 / 30,720 | 0 / 109,824 |

## 末端 LM Head 的供数对照

用前两层加实际请求的后处理尾段隔离 LM Head。两组共用页号轮转伪通道、地址、队列与 HBM 参数，Decode 各 GEMM 的历史返回速率标定均关闭。唯一变化是通过 `effective-read-service` 使用一次 HBM 本地有效供数，省去其后独立的 GPU 返回计费。表中是同一实机样本下的时延 MAPE。

| 算子 | 2K 基线 → 单次有效供数 | 4K 基线 → 单次有效供数 |
| --- | ---: | ---: |
| Prefill LM Head | 38.06% → **0.19%** | 37.84% → **0.18%** |
| Decode LM Head | 41.53% → **2.61%** | 41.50% → **2.58%** |
| Decode QKV | 13.85% → 17.24% | 13.97% → 15.62% |
| Decode 输出投影 | 4.52% → 23.63% | 2.95% → 25.07% |
| Decode Gate/Up | 27.11% → 7.66% | 26.27% → 8.27% |
| Decode Down | 18.17% → 14.11% | 17.38% → 14.68% |

LM Head 的模拟读量维持 1,244,659,712 B，配对读量 MAPE 约 0.005%。两组模拟时延约 973.16 µs 和 705.52 µs。它表明现有两段供数会给连续流式大投影叠加明显等待。相同调整使其它 GEMM 出现不同方向的偏差，所以上表的单次有效供数仍是独立消融。两档完整请求组合保留共同的供数配置。既有 1,766 GB/s 有效 HBM 速率、191 ns 冷热依赖链差和 GPU 返回模型继续作为共同对照。191 ns 缺少控制器单段依据，1,280 GB/s 缺少独立物理端口证据。 [旧参数来源与适用范围](OPERATOR_HBM_VALIDATION_20261207.md#1-依据与实现)

CUB 尾段的同范围验证中，更新状态存储几乎不改变 `logit_scan_init` 和 `logit_scan` 的误差。 [LM Head 配对](runs/all-operators-20261207-012854/final/lm_head_pairs.csv) · [同条件前两层](runs/all-operators-20261207-012854/final/memory_service_prefix.csv) · [CUB 末端消融](runs/all-operators-20261207-012854/final/tail_pairs.csv)

## 细粒度 HBM 联调

细粒度选项把物理通道共享的列命令与伪通道的独立数据总线分开调度。相同伪通道上的读写需要分时，共享物理通道的两个伪通道可在不同数据线上重叠。staged 写按 HBM 目的地址进入同一套调度，数据写完才发布可读副本。2K 前两层联调通过，并复跑了受控地址关系和写可见性测试。完整 36 层表使用共同供数配置，隔离算子变化。细粒度 HBM 的列到数据参数来自已发表的 HBM 参考配置，A100 的 bank/row 映射与实际重排仍待独立核验。 [细粒度 HBM 实现及混合路由实验](OPERATOR_HBM_VALIDATION_20261207.md#4-hbm-列命令数据总线和-staged-写)

## 复现

```bash
bash build.sh
out="runs/operator-source-recheck-$(date +%s%N)"
for length in 2048 4096; do
  python3 -B run.py "$out/$length" --modes coverage-profile --length "$length" \
    --qk-grid-stride --rope-fp32-table --hbm-sector-fill \
    --norm-in-place --kv-index-replay --elementwise-operands --input-copy-replay
done
```

单块 CUB 和 Decode split 元数据是独立消融，使用 `--scalar-scan`。合并后的完整请求采用共享 HBM 供数。另在 2K 前缀将组合修正接到已有伪通道列时序配置，回放完成，L2 与 HBM 拓扑单元测试均通过。用最终源码重跑后，2K 前两层的 39 个、4K 前两层的 37 个 Prefill 节点与完整组合组的日志逐字段一致。 [L2 测试](runs/all-operators-20261207-012854/l2-units.log) · [拓扑测试](runs/all-operators-20261207-012854/topology-units.log) · [组合与伪通道联调](runs/all-operators-20261207-012854/topology-combined-2k.log)

本轮有计时记录的进程 42 次，累计墙钟 **9,239.42 s**，包含并行实验和初期候选。
