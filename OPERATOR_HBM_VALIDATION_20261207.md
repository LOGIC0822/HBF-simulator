# yiming 算子精度与 HBM 列命令回放

**效果最明确的是 Prefill QK Norm。** 2K 和 4K 完整回放的时延 MAPE 分别为 **78.21% → 20.31%**、**55.57% → 5.88%**，有实机计数层的读量 MAPE 分别为 **17.86% → 9.94%**、**14.41% → 0.13%**。整请求读量 MAPE 为 **2.49% → 2.42%**、**3.01% → 2.60%**，整请求时延 MAPE 为 **2.66% → 2.80%**、**6.54% → 6.71%**。HBM 细化的列命令和数据传输回放通过了三种地址关系和 SDK 验证。

本轮从 Git `13f0528` 的 `yiming` 分支开始。模型和实机均使用 Qwen3-8B BF16、单卡 A100 80 GB PCIe 对应配置，输入为 LongBench SAMSum 2,048 token + 4 步 Decode，以及 PassageRetrieval-zh 4,096 token + 2 步 Decode。硬件基准按原请求输入和输出 token 配对。算子时延用 Nsight Systems，算子读量用 Nsight Compute。完整前向时延用独立的无 profiler CUDA Event，完整读量用整段 `dram__bytes_read.sum`。每个硬件采集点有五次重复。MAPE 是各有效配对的绝对相对误差平均。实机读量为零的配对保留原始字节，但百分比留空。

4K 新采集复核了 Prefill 的 487 次 launch 和每步 Decode 的 480 次 launch。另为两档请求的第 0、1 层补采 A100 kernel 计数，覆盖 Prefill、首步及末步 Decode，包括此前缺少同范围读量的 RMSNorm、QK Norm、RoPE 和 SiLU。比对 kernel 名称、grid、block、请求标识和输出 token 后，把这些字节加入逐算子表。CUDA Graph 关闭。以下整请求为 GPU 前向和 eager 提交等待的合计。纯设备时间也单独记录。 [测量原始目录](runs/accuracy-review-20261207-003935) · [新增计数明细](runs/accuracy-review-20261207-003935/full-final/a100-layer-counters.csv)

## 1. 依据与实现

| 改动 | 模型原来做什么 | 本轮做什么与来源 |
| --- | --- | --- |
| QK Norm grid-stride 回放 | 按 CTA 驻留组把完整 Q、K 视图交给 L2。两档 Prefill 都可被归到同一组，大量 head 的读写因此过于集中。 | 捕获的是 `fused_qknorm_half_warp`。SGLang 源码每 16 lanes 处理一个 128 维 head。每个 CTA 128 线程，一轮覆盖 8 个 head。Prefill 两档均为 1,728 CTA，每轮 13,824 个 Q/K head，2K 共 6 轮，4K 共 12 轮。每轮保留实际 head 首尾、Q/K 的 10,240 B 行宽、V 的行间空隙及按需读取的 Q/K 缩放因子。总计算预算沿用基线，按参与的 head 分摊。在一轮内仍用聚合请求，估算各 CTA 的共同进度。 [SGLang QK Norm 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/elementwise/qknorm.cuh) |
| RoPE 查表地址 | 按 BF16 元素宽度保留及索引 cos/sin 表，每位置 256 B。 | 捕获的 `fused_rope_kernel` 按 `kRopeDim * sizeof(float)` 取表。128 维每位置 512 B，按 FP32 扩大该对象和调整后续对象偏移。Q/K 仍用 BF16。相同逻辑适用 Prefill 和 Decode。 [SGLang RoPE 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/elementwise/rope.cuh) |
| 本地 HBM 扇区回填 | 读缺失时只传请求中尚未有效的字节，例如一个冷索引计 8 B。 | 本地缓存读缺失发对齐 32 B，记录额外回填字节。已有效及在途的字节保持原有状态和唤醒顺序。写回、绕过 L2 的流式请求和 HBF 页读有各自的路径。 [NVIDIA Nsight Compute 的内存流量定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-workload-analysis) |
| K/V 打包波次和索引依赖 | 打包按均分的行组推进。RoPE、Embedding 和 Logit Gather 的输入可在同一轮被提交。 | 用捕获的 TensorIterator `elementwise_kernel<128,4>`、实际 grid、寄存器和共享内存计算每波覆盖范围。加入 position→cos/sin、index→gather 的依赖，用一次对照观察它们的副作用。 [PyTorch CUDA Loops 实现](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Loops.cuh) · [NVIDIA CUDA 占用率与执行模型](https://docs.nvidia.com/cuda/cuda-programming-guide/) |
| FFN 权重和 GPU 脏写回 | 大权重的波次快速路径跳过标签更新，逐出压力较小。 | 单独测试取消 FFN 快速路径，以及和既有 32 B 脏扇区写回一起启用。两组都沿用同一 kernel launch 和当前分区映射。 [NVIDIA PTX 缓存操作](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators) |
| Decode Attention 部分结果布局 | 分片结果作为连续块交给归约核。 | 按捕获的两阶段 Triton kernel，把每个 head 的分片向量和 LSE 分别写入、读取，归约两波预读结束后发布最终向量。 [SGLang Decode Attention 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/decode_attention.py) |

本轮的算子对照沿用同一套 40 MiB L2、时钟、计算执行参数、HBM 有效服务配置和 `coverage-profile` 配置。**既有 1,766 GB/s 是 A100 连续读探针的有效载荷速率，191 ns 是两档依赖读的差值，1,280 GB/s 返回预算缺少独立物理端口证据。** 它们仍是消融的共同基线。NVIDIA 对该 A100 PCIe 型号公布的是 **1,935 GB/s** 的标称显存带宽。它和连续读有效速率可以同时成立。把这些旧模型值用于未来 HBF 绝对时延时，需要保留它们的校准范围。 [A100 规格表](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) · [旧参数审计](../hbf-parameter-audit-20261205/REPORT.md)

4K 的 Q/K 向量共 `4096 × 40 × 128 × 2 B = 40 MiB`，V、权重和别的激活还会占用缓存空间。逐轮回放允许上一轮的写、当前计算和下一轮的读取交错。原来把输入聚在一次大读取，推迟了最早一批计算和写出，也改变了查缓存的顺序。修正后 HBM 读量增加，同时缩短了等待。32 B 回填产生的额外字节在 `model_nodes.csv` 的 `node_l2_hbm_refill_extra_bytes` 列单列。 [算子回放与事件实现](src/qkv_replay.cpp)

## 2. 算子 A/B 与实机读量缺口

前缀试验取 2K 第 0 层和 4K 第 0、1 层，后续 Decode 步数保持原请求设置。它用于隔离改动的直接影响，完整回放的缓存历史见下一节。

| 改动与范围 | 时延 MAPE | 读量 MAPE | 判断 |
| --- | ---: | ---: | --- |
| 2K Prefill QK Norm，按实际 head 迭代 | 94.50% → **31.63%** | 17.42% → **9.88%** | 保留同一个计算预算，单层 38.39 → 25.98 µs，读量 17.30 → 18.88 MB，实机 20.95 MB |
| 4K Prefill QK Norm，按实际 head 迭代 | 55.27% → **5.70%** | 14.41% → **0.13%** | 两层合计读量 71.50 → 83.46 MB，实机 83.55 MB |
| 4K Decode QK Norm，同一规则 | 38.79% → 38.78% | 92.36% → 92.36% | 只有一轮 head，实机读缺失仍高出模拟 |
| 2K Prefill RoPE，单独修 FP32 表 | 23.92% → **21.56%** | 70.65% → **42.19%** | 捕获模板的实际数据布局 |
| 4K Prefill RoPE，单独修 FP32 表 | 36.24% → **35.09%** | 54.33% → **51.68%** | QK Norm 单独换迭代后，RoPE 读量误差也随它收到的 L2 状态降至 40.20% |
| 4K Decode KV 写入，32 B 回填 | 38.43% → 38.43% | 99.91% → 99.63% | 四个配对节点合计读 16 → 64 B，实机 17,152 B |
| 4K Prefill K/V 打包，单独改启动波次和依赖 | K 69.75% → 69.47%，V 63.36% → 64.27% | K 99.21% → 99.21%，V 68.78% → 68.44% | 保留实验对照，主要缺口来自真实 K/V 供数和 L2 驻留 |
| 2K／4K，取消 FFN 快速路径并启用脏写回 | Decode 大 GEMM 7.72%／5.79% → 7.76%／5.63% | 22 个旧有效配对 32.93%／29.63% → 33.51%／29.76% | 4K Gate/Up 的缺读减少，但 Down 的多读扩大。缓存策略没有整体收益 |
| 2K／4K，分开 Decode Attention 的向量与 LSE 数组 | 归约 12.56%／16.29% → 13.11%／16.81% | 两档均为 100% | 两种布局仍都模拟成完全命中 L2，逐算子预测未改善 |

4K 两层的绝对字节误差以 Prefill 大矩阵为主。Gate/Up 少读 146.04 MB，Down 多读 134.24 MB，RoPE 少读 47.70 MB，输出投影少读 47.58 MB，Prefill Attention 少读 20.08 MB。K/V 打包的时延和读量百分比都很大，两层合计仍少读约 22.19 MB。Decode 的 KV 写入、Attention 归约和 SiLU 还有 KB 级缺失。以 4K 两层两步 Decode 为例，Attention 归约累计实测 31,744 B，模拟为 0 B。

KV 写入此前还按单 kernel 复测过 30 次。实机 K/V 源请求的读取缺失超过索引所能解释的计数，目标写覆盖 128 个完整扇区。实测 HBM 读量中位数 1,664 B，范围 1,536–4,736 B。本轮组件采集第 0、1 层每次约 4.2–4.4 KB。两组采集窗口与缓存状态有差异，报告各自保留分母。用 32 B 取代 8 B 修正了索引粒度，剩余缺口需要源 K/V 的缓存命中和分区事件证据。 [逐算子消融](runs/accuracy-review-20261207-003935/prefix-enriched/operator_summary.csv) · [KV 写入独立复测](../../../.local/share/yiming-retired/20261206/historical-experiments/v3-decode-kv-read-20261204/REPORT.md)

FFN 标签路径加写回让 4K Prefill Gate/Up 两层的读量缺口降到约 31 MB，同时把 Down 的多读抬到约 226 MB，墙钟从 88.05 增到 180.52 s。索引依赖组使 2K Decode RoPE 的时延变准，但在 2K Prefill 将 RoPE 时延过度串行化。这两种方案目前用于独立实验。当前证据还指向三处共同难点：

- **缓存驻留和写可见性。** Decode 的 RMSNorm、SiLU、QK Norm、RoPE 和 KV 写入均出现实机 KB 级读而模拟大量命中。一次 L2 标签寿命和真实写入时序的误判，可以影响生产者后面多个算子。实测有些算子里同时存在较少 HBM 写流量。需按生产者、消费者和分区命中配对验证，简单全局开写回无法同时改善两档。
- **Attention 的流量与时延。** Prefill 仍受 CTA 竞争、实际地址映射、L2 驻留和分阶段重读影响。Decode KV 分片步序的读量已很接近实机。后续归约的模型把部分结果合并成连续视图，实机是带 split 步长的独立输出和归一化统计，并读 `kv_indptr`／split 元数据。现有计数能证实缺失，需进一步配对具体地址及回填，才能把它分配给元数据、部分结果或其他缺失。 [SGLang Decode Attention 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/decode_attention.py)
- **时延关键路径。** LM Head 的偏慢、Decode QKV 的供数约束，以及小算子共用的固定提交开销，需要独立的发射、返回和命令占用证据。把整个 HBM 路径换成单阶段的旧消融同时推快了 QKV 和输出投影，整体大 GEMM 精度退化。本轮没有用这些误差重新拟合返回带宽。 [此前的 HBM 供数消融](../hbf-hbm-validation-20261206/REPORT.md)

## 3. 完整 36 层回放

完整组合包含 QK Norm grid-stride、FP32 RoPE 表和本地 HBM 32 B 扇区回填。Prefill 基线已经比 A100 偏快，修正 QK Norm 的局部等待后，前向时延误差还受其它算子的偏差与原有 eager 提交时间影响。2K 和 4K 的基线逐节点账本均与历史运行逐字节一致。清理未采用的试验代码后，重跑两个前缀，2K 的 25 个、4K 的 37 个 Prefill 节点与本轮完整修正组的对应账本逐字段一致。

| 请求 | 配置 | 范围 | 模拟／A100 P50（ms） | 时延 MAPE | 模拟／A100 P50（GB） | 读量 MAPE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2K + 4 | 基线 | Prefill | 144.218 / 154.843 | 6.90% | 39.900 / 42.471 | 6.06% |
| 2K + 4 | 基线 | Decode 合计 | 149.210 / 146.296 | 2.12% | 61.757 / 61.780 | 0.04% |
| 2K + 4 | 基线 | 整请求 | 293.428 / 301.611 | 2.66% | 101.657 / 104.251 | 2.49% |
| 2K + 4 | 只改扇区回填 | Prefill | 144.218 / 154.843 | 6.90% | 39.900 / 42.471 | 6.06% |
| 2K + 4 | 只改扇区回填 | Decode 合计 | 149.210 / 146.296 | 2.12% | 61.757 / 61.780 | 0.04% |
| 2K + 4 | 只改扇区回填 | 整请求 | 293.428 / 301.611 | 2.66% | 101.657 / 104.251 | 2.49% |
| 2K + 4 | 算子和扇区修正 | Prefill | 143.790 / 154.843 | 7.18% | 39.979 / 42.471 | 5.88% |
| 2K + 4 | 算子和扇区修正 | Decode 合计 | 149.210 / 146.296 | 2.12% | 61.757 / 61.780 | 0.04% |
| 2K + 4 | 算子和扇区修正 | 整请求 | 293.000 / 301.611 | 2.80% | 101.735 / 104.251 | 2.42% |
| 4K + 2 | 基线 | Prefill | 298.593 / 333.475 | 10.34% | 81.691 / 85.190 | 4.11% |
| 4K + 2 | 基线 | Decode 合计 | 74.662 / 66.245 | 12.56% | 31.482 / 31.495 | 0.04% |
| 4K + 2 | 基线 | 整请求 | 373.255 / 399.668 | 6.54% | 113.173 / 116.685 | 3.01% |
| 4K + 2 | 只改扇区回填 | Prefill | 298.593 / 333.475 | 10.34% | 81.691 / 85.190 | 4.11% |
| 4K + 2 | 只改扇区回填 | Decode 合计 | 74.662 / 66.245 | 12.56% | 31.482 / 31.495 | 0.04% |
| 4K + 2 | 只改扇区回填 | 整请求 | 373.255 / 399.668 | 6.54% | 113.173 / 116.685 | 3.01% |
| 4K + 2 | 算子和扇区修正 | Prefill | 297.884 / 333.475 | 10.55% | 82.174 / 85.190 | 3.54% |
| 4K + 2 | 算子和扇区修正 | Decode 合计 | 74.662 / 66.245 | 12.56% | 31.482 / 31.495 | 0.04% |
| 4K + 2 | 算子和扇区修正 | 整请求 | 372.546 / 399.668 | 6.71% | 113.657 / 116.685 | 2.60% |

| 请求 | 配置 | 模型设备时间（ms） | 模拟引擎（s） | 总墙钟（s） | 峰值 RSS（MiB） | 节点 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2K + 4 | 基线 | 189.04 | 868.20 | 869.32 | 270.08 | 2443 |
| 2K + 4 | 只改扇区回填 | 189.04 | 885.16 | 886.31 | 270.04 | 2443 |
| 2K + 4 | 算子和扇区修正 | 188.61 | 893.18 | 894.31 | 269.77 | 2443 |
| 4K + 2 | 基线 | 321.60 | 1,768.46 | 1,769.68 | 348.09 | 1447 |
| 4K + 2 | 只改扇区回填 | 321.60 | 1,735.48 | 1,736.65 | 351.38 | 1447 |
| 4K + 2 | 算子和扇区修正 | 320.89 | 1,672.53 | 1,673.66 | 279.11 | 1447 |

**逐算子时延和 HBM 读量 MAPE**。单位是 %，按基线 → 算子和扇区修正列出。`—` 表示缺少有效实机配对。

| 阶段 | 算子 | 2K 时延 | 2K 读量 | 4K 时延 | 4K 读量 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | `activation` | 0.36 → 0.36 | 0.76 → 0.76 | 1.07 → 1.07 | 0.00 → 0.00 |
| Prefill | `down` | 4.11 → 4.11 | 1.44 → 1.44 | 5.01 → 5.01 | 13.33 → 13.33 |
| Prefill | `embedding` | 16.91 → 16.91 | — | 17.25 → 17.25 | — |
| Prefill | `final_norm` | 19.82 → 19.82 | — | 17.85 → 17.85 | — |
| Prefill | `gate_up` | 8.02 → 8.02 | 8.36 → 8.36 | 7.72 → 7.72 | 8.03 → 8.03 |
| Prefill | `infrastructure_copy` | 24.77 → 24.77 | — | 23.19 → 23.19 | — |
| Prefill | `DeviceScanInitKernel` | 39.69 → 39.69 | — | 40.24 → 40.24 | — |
| Prefill | `DeviceScanKernel` | 60.75 → 60.75 | — | 61.08 → 61.08 | — |
| Prefill | `_small_copy_kernel` | 67.49 → 67.49 | — | 69.15 → 69.15 | — |
| Prefill | `create_flashinfer_kv_indices_triton` | 42.41 → 42.41 | — | 43.01 → 43.01 | — |
| Prefill | `unrolled_elementwise_kernel` | 60.65 → 60.65 | — | 60.88 → 60.88 | — |
| Prefill | `kv_pack_k` | 66.79 → 66.79 | 100.00 → 100.00 | 72.18 → 72.18 | 99.13 → 99.13 |
| Prefill | `kv_pack_v` | 69.93 → 69.93 | 100.00 → 100.00 | 66.27 → 66.22 | 67.78 → 67.26 |
| Prefill | `kv_store` | 11.87 → 11.87 | 44.57 → 44.57 | 27.42 → 26.96 | 35.29 → 33.88 |
| Prefill | `logit_cast` | 70.66 → 70.66 | — | 69.94 → 69.94 | — |
| Prefill | `logit_gather` | 80.15 → 80.15 | — | 79.46 → 79.46 | — |
| Prefill | `logit_meta` | 60.88 → 60.88 | — | 62.43 → 62.43 | — |
| Prefill | `logit_scan` | 55.53 → 55.53 | — | 55.09 → 55.09 | — |
| Prefill | `logit_scan_init` | 50.16 → 50.16 | — | 50.99 → 50.99 | — |
| Prefill | `logit_select_index` | 48.09 → 48.09 | — | 46.43 → 46.43 | — |
| Prefill | `logits` | 38.08 → 38.08 | — | 37.86 → 37.86 | — |
| Prefill | `norm1` | 21.50 → 21.50 | 52.15 → 52.15 | 18.57 → 18.57 | 41.73 → 41.73 |
| Prefill | `norm2` | 17.04 → 17.04 | 10.41 → 10.41 | 18.05 → 18.05 | 0.01 → 0.01 |
| Prefill | `oproj` | 8.07 → 8.07 | 17.41 → 17.38 | 8.82 → 8.82 | 15.73 → 15.73 |
| Prefill | `prefill_attention` | 17.76 → 17.72 | 18.53 → 18.79 | 17.70 → 17.70 | 17.25 → 17.25 |
| Prefill | `qknorm` | 78.21 → 20.31 | 17.86 → 9.94 | 55.57 → 5.88 | 14.41 → 0.13 |
| Prefill | `qkv` | 8.88 → 8.88 | 6.31 → 6.31 | 9.19 → 9.19 | 4.55 → 4.55 |
| Prefill | `rope` | 32.35 → 30.25 | 70.39 → 41.68 | 36.45 → 29.46 | 54.33 → 37.81 |
| Prefill | `splitk_init:down` | 24.44 → 24.44 | — | — | — |
| Decode | `activation` | 39.39 → 39.39 | 100.00 → 100.00 | 40.95 → 40.95 | 100.00 → 100.00 |
| Decode | `decode_attention_reduce` | 10.60 → 10.60 | 100.00 → 100.00 | 12.96 → 12.96 | 100.00 → 100.00 |
| Decode | `decode_attention_tiles` | 10.88 → 10.88 | 0.15 → 0.15 | 11.03 → 11.03 | 0.17 → 0.17 |
| Decode | `down` | 1.92 → 1.92 | 0.03 → 0.03 | 2.28 → 2.28 | 0.03 → 0.03 |
| Decode | `embedding` | 57.28 → 57.28 | — | 59.92 → 59.92 | — |
| Decode | `final_norm` | 53.44 → 53.44 | — | 54.06 → 54.06 | — |
| Decode | `gate_up` | 2.09 → 2.09 | 0.03 → 0.03 | 2.58 → 2.58 | 0.04 → 0.04 |
| Decode | `DeviceScanInitKernel` | 44.09 → 44.09 | — | 46.83 → 46.83 | — |
| Decode | `DeviceScanKernel` | 64.23 → 64.23 | — | 66.20 → 66.20 | — |
| Decode | `_small_copy_kernel` | 58.37 → 58.37 | — | 60.07 → 60.07 | — |
| Decode | `create_flashinfer_kv_indices_triton` | 79.38 → 79.38 | — | 85.79 → 85.79 | — |
| Decode | `get_num_kv_splits_triton` | 71.20 → 71.20 | — | 72.66 → 72.66 | — |
| Decode | `unrolled_elementwise_kernel` | 57.40 → 57.40 | — | 59.88 → 59.88 | — |
| Decode | `vectorized_elementwise_kernel` | 45.04 → 45.04 | — | 47.81 → 47.81 | — |
| Decode | `kv_store` | 34.22 → 34.22 | 99.70 → 98.82 | 36.27 → 36.27 | 99.90 → 99.59 |
| Decode | `logit_cast` | 66.44 → 66.44 | — | 67.19 → 67.19 | — |
| Decode | `logits` | 41.55 → 41.55 | — | 41.52 → 41.52 | — |
| Decode | `norm1` | 54.07 → 54.07 | 68.27 → 68.27 | 55.36 → 55.36 | 68.34 → 68.34 |
| Decode | `norm2` | 53.64 → 53.64 | 61.55 → 61.55 | 54.93 → 54.93 | 61.90 → 61.90 |
| Decode | `oproj` | 5.24 → 5.24 | 0.03 → 0.03 | 4.19 → 4.19 | 0.05 → 0.05 |
| Decode | `qknorm` | 34.39 → 34.37 | 92.13 → 92.13 | 36.08 → 36.06 | 92.36 → 92.36 |
| Decode | `qkv` | 18.16 → 18.16 | 0.05 → 0.05 | 17.63 → 17.63 | 0.08 → 0.08 |
| Decode | `rope` | 48.44 → 48.43 | 97.21 → 94.26 | 49.38 → 49.38 | 97.20 → 94.22 |
| Decode | `splitk_init:gate_up` | 7.40 → 7.40 | — | 6.35 → 6.35 | — |

逐节点 CSV 包含每个实际回放的 kernel、节点累计读写、时延和实机样本数。新计数仍只覆盖部分层和步。各指标可分别检查源数据。 [逐节点配对](runs/accuracy-review-20261207-003935/full-final/operator_breakdown.csv) · [全量逐算子汇总](runs/accuracy-review-20261207-003935/full-final/operator_summary.csv) · [前向汇总](runs/accuracy-review-20261207-003935/full-final/summary.csv)

## 4. HBM 列命令、数据总线和 staged 写

伪通道服务新增 `column-data-latency READ_NS WRITE_NS`。一笔事务依次经过请求排队、抢占同物理通道的列命令槽、等待列到数据的时间、占用本伪通道的 32 B 数据突发，再交付后端。两个伪通道有独立数据线，共用列命令资源。同一伪通道的数据窗口互斥，方向切换的间隔从数据传输的结束开始算。统计重叠时看实际的数据窗口。预订了未来的数据窗口的命令不会提前计作数据已在传输。 [AMD PG276 HBM 拓扑](https://docs.amd.com/r/en-US/pg276-axi-hbm/HBM-Topology) · [ICCAD 2021 对 HBM2 伪通道和列命令的分析](https://www.ece.mcmaster.ca/faculty/hassan/assets/publications/hbm_iccad2021.pdf#page=3)

参考实验的命令到数据使用 **14 ns 读、2 ns 写**。它来自 HPCA 2017 论文 Table II 的 HBM 参考配置，`tCL=14 ns`、`tWL=2 cycles`，该配置每 pin 2 Gb/s DDR 即 1 GHz 接口时钟。**这是论文参考配置的敏感性试验。** 旧控制的通道数、地址条带、队列深度和切换时间在 A/B 中都一样。为了只比较命令在时间轴的位置，从继承的读完成延迟预算中扣出相同的 14 ns。无争用单读的合计预算相同，排队和读写重叠按新事件推进。写用已有的 `write-data-completion`，目标副本等最后一个写 burst 完成才发布。 [HPCA 2017 HBM stack configuration](https://d1qx31qr3h6wln.cloudfront.net/publications/HPCA_2017_Subchannels.pdf#page=8) · [伪通道源码](src/hbm_topology.hpp)

SystemC/SDK 验证使用同一源页扩展三种地址关系。表里的 ns 是单元测试的可重复时间，计时参数由测试设定。真实 HBF 板的时延不在这组指标内。

| GPU 读对 staged 写的位置 | GPU 读数据启动等待 | GPU 读回调 | 总线重叠 | 检查 |
| --- | ---: | ---: | ---: | --- |
| 同一伪通道 | 10.5 ns | 28.5 ns | 0 ns | 方向切换后才允许读上总线 |
| 同物理通道的另一个伪通道 | 5 ns | 23 ns | 8 ns | 列命令时隙共享，数据能够同时传 |
| 不同物理通道 | 5 ns | 23 ns | 8 ns | 控制器和数据线独立 |

每次 staged 单页写 128 个 32 B burst。三组均验证 GPU 读请求可完成、写入前不能读取副本、回读使用同一发布代号与目的地址。测试还检查独立控制器的回调与参考单读一致，以及多口同时写时不会重复累计重叠。 [单元测试日志](runs/accuracy-review-20261207-003935/topology-final-suite.log) · [测试源码](tests/test_hbm_topology.cpp)

同一条 LongBench 基于 2K 输入，从前 1,024 token 的缓存前缀取数，回放前两层加四步 Decode。纯 HBM 与 direct 保留 80 GB HBM，staged 用 40 GB HBM 的对照配置。两个 HBF 路由调用真实 SDK 库，通过模拟时钟计量。本用例只有单卡布局，测的是资源服务与可见性。它没有并发吞吐或 SLA 数据。

| 路由 | 列/数据合并 → 分开，Prefill 模拟时延 | Decode 设备时间 | HBF 页 | HBM 副本写 | 模拟墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 纯 HBM | 5.846 → 5.854 ms | 2.781 → 2.781 ms | 0 | 0 B | 78.31 → 112.68 s |
| 部分 HBM 替换，staged | 7.098 → 7.110 ms | 2.780 → 2.780 ms | 14,336 | 58,720,256 B | 87.70 → 123.88 s |
| 保留 HBM 并加入 HBF，direct | 7.068 → 7.076 ms | 3.016 → 3.016 ms | 14,336 | 0 B | 77.96 → 109.47 s |

staged 副本回读在两个版本都是 293,601,280 B。核对了接受、SDK 完成、RX 收齐、HBM 写提交、发布、GPU 供数的先后。列事件分开后，staged 的 SDK 完成到副本发布中位时间为 28.26 → 30.26 ns。首次 GPU 可用为 241.11 → 237.16 ns。该负载里，staged 写与 GPU 本地读重叠的占比从 0.000306% 到 0.000372%，分母为各伪通道上 GPU 本地读的累计占线时间。受控用例验证了并行能力，LongBench 前缀给出了本次实际出现的重叠。纯 HBM 2K 前缀同样隔离比较，16 个 Decode 大 GEMM MAPE 7.7205% → 7.7203%，22 个有效读量配对 MAPE 32.953% → 32.950%，墙钟 66.68 → 89.75 s。这条路径适用于在所列地址映射和时序假设下检查资源关系。当前对照没有提供全模型、真机 HBF 或按 bank 的确定时延结论。 [Hybrid 汇总](runs/accuracy-review-20261207-003935/hybrid-score-v1/summary.csv) · [Hybrid 逐算子](runs/accuracy-review-20261207-003935/hybrid-score-v1/operator_breakdown.csv) · [接收端发布核对](runs/accuracy-review-20261207-003935/hybrid-score-v1/hbf_receiver_validation.csv)

细粒度 HBM 与 32 B 扇区回填同时开启的 staged 回归也完成了。GPU 本地读、HBM 副本回读、HBM 副本写三个字节数相同，SDK 事件与接收端发布账本逐字节相同。 [联合回归](runs/accuracy-review-20261207-003935/pc-column-ref-sector-hbm_replace_hbf)

共享物理通道的数据和命令关系有公开证据。A100 物理地址到伪通道、bank、row 的映射及控制器内部重排细节仍需要实机验证。当前模拟可分辨同伪通道竞争、同物理通道的命令竞争和跨控制器并行。对于同一伪通道内的相同到达序列，bank/row 不同带来的开行、关行及行缓冲命中差仍不可观测。此前 40 通道 bank/开行候选在 2K／4K 前缀的大 GEMM MAPE 从 6.29%／6.65% 走到 6.42%／6.67%。要升级到这一层，需先稳定辨别 A100 的同伪通道同 bank 与同伪通道不同 bank 地址对，并留出同一通道内的时延分布做检验。 [原 40 通道对照与地址测试](VALIDATION_YIMING.md#2-hbm-细化对时延读量和墙钟的影响)

## 5. 复现

```bash
bash build.sh
out="runs/operator-check-$(date +%s%N)"
for pair in '2048 2k' '4096 4k'; do
  read -r length label <<< "$pair"
  python3 -B run.py "$out/base-full-$label" --length "$length" --modes coverage-profile
  python3 -B run.py "$out/full-refill-$label" --length "$length" --modes coverage-profile --hbm-sector-fill
  python3 -B run.py "$out/full-source-$label" --length "$length" --modes coverage-profile \
    --qk-grid-stride --rope-fp32-table --hbm-sector-fill
done
bash build.sh --probe
bash build.sh --test-hbm-topology
for mode in column-timing column-same column-peer column-independent column-multi; do
  build/test_hbm_topology "$mode"
done
root=runs/accuracy-review-20261207-003935
python3 -B run.py "$out/column" --length 2048 --last-layer 0 --modes coverage-profile \
  --hbm-topology "$root/pc-column-ref.txt"
python3 -B "$root/score_review.py" "$out/scored" full --add-new-counters --simulation-root "$out"
```

旧基线直接复跑，改动通过独立参数组合。打包波次和索引依赖、只让 FFN 大权重走标签、分开 Decode Attention 部分结果等候选均保留在实验补丁和账本中。主代码保留已验证的 QK Norm 回放、FP32 表和扇区回填选项，以及既有的 `--l2-write-back`。工件目录还包含计数器、受控列事件和原始模拟耗时。 [候选实验补丁，相对于 13f0528](runs/accuracy-review-20261207-003935/experiment-worker.diff)

本轮有计时记录的模拟进程 36 次，累计墙钟 **10,073.89 s**。A100 采集进程 5 次，累计 **795.67 s**。合计 **10,869.56 s**。各运行有并发，累计值是进程耗时之和。
