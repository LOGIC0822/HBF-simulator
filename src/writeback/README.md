# HBF 通用页写回

写回接收一组已经在 HBM 准备好的逻辑页，按 **HBM 源页读 → TX 写入 → TX 读出 → HBF SDK 页写 → ACK 释放 TX 槽** 推进。输入与模型、层数、张量形状和 K/V 类型无关。它适用于把 KV、权重或其他数据整理为页后的写回时序实验。

| 文件 | 职责 |
|---|---|
| [writeback.hpp](writeback.hpp) | 定义页描述、TX 放置、在途额度、完成事件和流量统计。C++ 调用方通过 `hbf::writeback::run()` 提交页列表，可以传回调接收逐页 ACK。 |
| [writeback.cpp](writeback.cpp) | 模拟 HBM 和 TX 端口，管理就绪队列及并发额度，向合作方 SDK 提交 4 KiB 页写，处理背压和完成。该入口拥有 SystemC 时钟和设备，每个进程执行一次。 |
| [main.cpp](main.cpp) | 命令行入口，解析 CSV 和参数，写出逐页事件与汇总。生成的可执行文件沿用 `hbf_kv_save_benchmark`。 |

## 用任意页清单运行

三列都是十进制整数。地址列使用 **4 KiB 页号**，写目标的字节地址是 `target_page × 4096`。每一行发起一笔写，允许目标页号不连续。源页号保存在事件里，HBM 端口按字节量和排队计时。有效字节数取 1 到 4096，SDK 写请求仍按整页计量。例如 `pages.csv` 可以是：

```csv
source_page,target_page,valid_bytes
100,9,4096
900,2,2048
1200,16,1024
```

在仓库根目录构建并运行。构建默认使用本机的合作方 SDK 和 SystemC。换目录时可设置 `HBF_SDK_ROOT` 和 `SYSTEMC_ROOT`。

```bash
bash build.sh --writeback

build/hbf_kv_save_benchmark pages.csv 16 32 sram-events.csv sram
build/hbf_kv_save_benchmark pages.csv 16 32 hbm-events.csv hbm
```

这里的 16 是 TX 槽数，对应 64 KiB。32 是设备额度。任意时刻同时占用的 TX 槽最多是两者中的较小值。两个命令用同一批页，分别将 TX 放在 SRAM 和 HBM 中。SRAM 每页共记 8 KiB TX 流量，另记 4 KiB HBM 源页读。HBM 组将三笔访问都记在 HBM，共 12 KiB。逐页 CSV 记录预留、提交和 ACK 的仿真时间，单位是 fs。

## Qwen3 输入和其他入口

已有 Qwen3 工作负载会把实测 KV 槽位转换为 `page_id,layer,kind,source_page,valid_bytes` 格式。工具仍接受这种格式，目标页为 `page_id`，输出保留原来的逐页字段与汇总字段，已有扫参脚本可沿用。

通用路径的结果是端口流量、等待和 SDK 确认时间。ACK 对应设备易失写缓冲接收。在线推理内部的本地写仍由 [Memory::write_local()](../memory.cpp#L343) 计时。

## 在模拟器运行中直接发指令

原生模拟器的 [Memory 接口](../memory.hpp) 接受地址、长度及完成回调。一次仿真可以在同一个 `Memory` 和 `SystemCDevice` 实例上发本地写、HBF 写回和读请求，调用 `run()` 或 `run_until()` 推进。此入口直接使用回调，不依赖 CSV。

```cpp
using namespace hbf_hybrid;

// 在构造 Memory 前，设置 config.tx_capacity = page_bytes 或更多整页。
// TX 放 HBM 时设 config.tx_in_hbm = true。
SystemCDevice device;
Memory memory(config, &device);

memory.write_local(hbm_source, page_bytes, [&](Time, bool ok) {
    if (!ok) return;
    memory.writeback_page(hbm_source, hbf_target, [&](Time ack, bool accepted) {
        // 在这里处理 HBF 页写完成。时间单位为 fs。
    });
});
memory.run();
```

`writeback_page()` 接受两个按 4 KiB 对齐的**字节地址**，每次提交一页。写回先占 TX 槽，再依次走 HBM 读和 TX 写、读，完成后与 HBF 读共享 SDK 请求额度。TX 默认占用 SRAM，`tx_in_hbm` 可将它移到 HBM。`lhb_in_hbm` 则将 Direct 路径的 LHB 移到 HBM，填入和读出都经过配置的 HBM 控制器。LHB 与 TX 都放到 HBM、RX 容量为 0 时，Direct 回读和页写回可以使用 0 B 的 SRAM。

调用方须在发写回指令前准备源页，并保持源页稳定至回调。目标页有写请求在途时不能登记为读源。收到 ACK 后，可以登记为不可变读源，再用 `Memory::read(Route::direct, ...)` 或 `Route::staged` 模拟读回。不可变读源在该次运行中保留，避免覆盖后仍读到旧的 LHB/HBM 副本。SDK 回调表示设备暂存的接收状态，回读测试覆盖的是时序和字节计数。仓内 [直接调用测试](../../tests/test_systemc_writeback.cpp) 演示了这条路径。

## HBM 压力下写回与回读

原生回放可以在相同 HBM 背景读流量下比较 SRAM 缓冲和 HBM 缓冲。先向已准备好的本地 HBM 页发起写回，等待所有 ACK，然后登记 HBF 源页并发起回读。背景流速率是提供给 HBM 的流量，实际完成字节见结果。该程序的缺省值沿用原独立实验配置。

~~~bash
bash run_v4.sh build --kv-hbm-pressure
build/hbf_kv_hbm_pressure roundtrip sram 0 9437184 1500
build/hbf_kv_hbm_pressure roundtrip hbm 0 9437184 1500
~~~

依次传入操作（`attention`、`append`、`spill` 或 `roundtrip`）、缓冲位置、热读字节、操作字节和背景读 GB/s。可用 `--sram-layout` 显式设置 SRAM 总量、LHB、TX、RX（单位为字节）、读口与写口带宽（单位为 GB/s）。写口带宽填 0 表示读写共享一个端口。

v4 Worker 的场景读配置支持可选的 `sram` 对象。使用 `capacity_bytes`、`lhb_bytes`、`tx_bytes` 和 `rx_bytes` 分配 4 KiB 对齐的空间。可选的 `write_port` 启用独立写端口。设有专用 `ports.rx` 时，RX 使用该专用端口。配置的容量与端口组织写入 Worker 账本。在线 Qwen 的 KV 写入沿本地 HBM 路径，页写回由原生接口和独立回放触发。
