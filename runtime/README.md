# v4 回放输入

本目录保存 Worker 配套的 Python 实现和 C++ 头文件。运行时通过 `HBF_REPLAY_INPUT_ROOT` 指定实采输入包，捕获图由 `--captured-workload` 单独传入。

输入包按以下目录组织。

| 相对输入根目录 | 所需内容 |
| --- | --- |
| `qwen3-longbench-whitebox-20261127/` | `ir/instruction_index.json` 以及索引引用的 QKV 模块与 SASS。 |
| `hbf-cosim-v2-longbench-hbm-20261127/evidence/qwen3-longbench-whitebox-20261127/` | `prediction_contract.json`、`ir/dense_launches.json` 和该目录的配套前向图证据。 |
| `hbf-cosim-v2-longbench-hbm-20261127/evidence/qwen3-prefill-softmax-fidelity-20261126/` | 硬件参数、算子微基准和图模板所读的 `probe/` 文件。 |
| `hbf-cosim-v2-longbench-hbm-20261127/evidence/qwen3-all-op-dag-e2e-20261126/` | 若输入包引用该目录，保留对应前向图证据。 |
| `qwen3-attention-trace-driven-20261130/demand/2048/template.bin` | 可选的匹配 2K Prefill Attention 轨迹。无匹配轨迹时采用 Resident CTA。 |

输入地址和布局与采集图配套。带哈希的指令证据在读取时校验。旧索引中若含采集机的绝对路径，运行时优先查找输入根目录下对应的相对文件。
