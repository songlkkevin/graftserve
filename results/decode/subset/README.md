# H20 基座和任意变体子集

[实验结论](../../../docs/EXPERIMENTS.md#10-h20-基座与任意变体子集) · [GPU 复现方法](../../../graftserve-code/kernels/README.md#基座和任意变体子集) · [指标定义](../../../docs/KERNEL_GOALS.md#decode-的带宽与时间目标)

模型槽位按 [models.json](../../../graftserve-code/compression/models.json) 中各族的顺序编号。0 为基座，1–4 为变体。K 含基座。`023:8,1,1` 表示基座 8 行、槽位 2 和 3 各 1 行。`023:8` 则表示三者各 8 行。每族 15 种组合，每种组合 6 种行数。

| 表 | 读取方式 |
|---|---|
| [timings.csv](timings.csv) | 每个方法、层、形状一行。P50、P95、加速比、η 等列分别取各轮中位数。`meets_95` 和 `faster` 都是通过的种子数，分母用 `runs`。`route` 标出实际执行的内核。 |
| [cases.csv](cases.csv) | 每个种子、层、形状一行。主结果筛选 `series=paired`。对 `meets_95` 求和统计通过次数。 |
| [seeds.csv](seeds.csv) | 以实验、K、家族、投影、种子分组，定位未达标的用例和最差有效带宽。 |
| [traffic.csv](traffic.csv) | 独立的 Nsight Compute 任务。每组累加实际 kernel 的 DRAM 读写和时长，包含输入重排与归约。硬件带宽比 `dram_ratio` 与整图事件的 η 分开使用。 |
| [span.csv](span.csv) | 三层同类投影的图启动诊断。每个样本都是三次投影的总时长，不混入单投影达标数。 |
| [launch5.csv](launch5.csv) | 直接提交与单图回放的五轮复测。种子 8501–8505。用相同流和地址，按模式分别对照 cuBLAS。 |
| [launch.csv](launch.csv) | 已准备命令直接执行与图回放的配对测量。每种模式均使用同模式的 cuBLAS。两个家族各 360 个用例，种子 9601–9603。 |
| [jobs.csv](jobs.csv) | 每个正式计时、计数任务的 UTC 时间、参数、构建指纹与原始文件 SHA-256。峰值显存包含校验和对照。应用重放的 UTC 起止时间是最后一遍应用的时间，完整区间可查归档中的任务日志。 |

## 各批次

| series | 范围 | 种子 | 用例与种子组合数 |
|---|---|---|---:|
| paired | 两族中层，cuBLAS 和选择性投影交替回放 | 8501–8505 | 3,600 |
| controls | 中层另加独立 Direct12、分离布局，五模型另加 v8 | 8501 | 720 |
| rotate | 两族首、中、末层轮换，每层分别计分 | 8601–8605 | 10,800 |
| stack | 同一张图依次执行 QKV、O、Gate/Up、Down，输入相互独立 | 8701–8703 | 540 |
| steady | 中层 Gate/Up，每个方法每轮 1,001 次回放 | 8801–8803 | 540 |
| app | 中层全部行数，不清缓存的应用重放 | 8501 | 720 |
| cold | 中层每模型 1、8 行，附加对照，每个 kernel 重放前清缓存 | 8501 | 240 |

时间单位为 µs，容量和读写量用字节，带宽为十进制 TB/s。`q_ref` 和 `q` 是整组投影含全部输入输出的逻辑字节。`resident` 包含五个槽位。`scratch` 只计输入重排显式分配的全局工作区。`speedup` 为同轮 cuBLAS P50 除以该方法 P50。`eta` 为 `speedup × q / q_ref`。`limit_us` 为 `ref_us × q / q_ref / 0.95`。临界点按原始值判定，表内显示值做了舍入。

## 离线复核

本地原始归档为 `gpu-runs/graftserve-h20-subset-20261223.tar.gz`。在空目录中解压，使用带 NumPy 的 Python 3 运行 `bash verify.sh`，无需 GPU 和权重。脚本先校验原始事件、命令、日志、源码和版本指纹，再从独立 CPU 字节表和 GPU 原始记录重新生成八张表，逐字节核对。归档不含模型权重、动态库或整个终端日志。

归档 SHA-256 为 `220567cd0fb824d0d6fb3488e93f6087a6e558e03a4146c3b5586cb1dfc4e8b0`。
