# 联合布局上的仅基座投影

[实验说明](../../../docs/EXPERIMENTS.md#11-h20-联合布局仅基座) · [GPU 复现](../../../graftserve-code/kernels/README.md#基座和任意变体子集)

- [launch.csv](launch.csv) 记录 Qwen3 第 18 层和 Llama 第 16 层的四类投影，每种模式 32 个用例、五个种子。每行的 `ref_us` 和 `p50_us` 是同一模式、同一轮的 cuBLAS 和联合布局算子中位耗时，单位 µs。`0:8` 表示仅基座有 8 行输入。分别统计 `eager` 和 `graph`。
- [traffic.csv](traffic.csv) 记录独立的 Nsight Compute 清缓存测量，种子 8531。每个用例各有一行 `cublas` 和 `subset`。`resident` 仍计五个槽位。`subset` 的 `q` 仅计 Direct12 基座及输入输出。对照硬件读量时从 `q` 减去输出字节。

本地原始归档为 `gpu-runs/graftserve-h20-base-only-20261223.tar.gz`，SHA-256 为 `ad87ff51333081c993abd608530aa8bf8cbf1b2530d08833a29cd0d52d67e968`。在空目录解压，安装 NumPy 后执行 `bash verify.sh`，可在 CPU 上校验 98 份文件并重建两张表。归档保留计时版本的测试脚本和去掉一条重复拒绝断言后的复测脚本。两次验证的 CUDA 代码和构建产物相同。
