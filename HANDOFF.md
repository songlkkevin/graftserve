# GraftServe 当前进度与交接清单 (HANDOFF)

> 更新：2026-12-11 ｜ 目标：**NSDI '28 Spring（预计 2027.04 中下旬）**

## 1. 已冻结的核心结论
1. **定位与 Motivation**：面向任意微调 Checkpoint（FFT / SFT / DPO / RLVR / 社区发布权重）的**通用无损多模型推理系统**；gKSM（页级精确去重）在 FFT 模型上失效（`<1%`）。
2. **变换（T2）**：单调 ULP 模减 + ZigZag，比纯 XOR 多省 `0.8–1.6 bpw`；T3 去偏收益 `±0.01 bpw`，已弃用。
3. **压缩算法（C4，已冻结）**：100% Bit-Exact（`max_abs_uint16_diff == 0`），无熵编码均值 **5.68 bpw**（省 BF16 `64.5%`、省 ZipServ `49.6%`，距 `rANS-64` 仅 `+0.83 bpw`），统一收敛至 4 组 `(b1, b2)` 档位 `{(0,4), (0,8), (2,6), (4,8)}` + Tile-local COO 异常值。
4. **谱系分支与严格 Depth-1 口径**：同支挂 `instruct` 再省 `4.8%–20.6%`（`openscholar` 降至 `2.63 bpw`），跨支强挂膨胀 `+16%–+85%`。单卡严格采用 **Depth-1**（如 Qwen 5 FT 无 `qwen-base` 流量时直接以 `qwen-instruct` 为单根，约 `34.6 GB`）；多卡由调度器将 `Base 支` 与 `Instruct 支` 分置不同 GPU。

## 2. 待办清单（按优先级）

### 杂项同步
- [ ] 将本地文档 `commit & push` 到 `origin/main`；把远端编码评测脚本（`eval_spec.cpp`、`run_full_spec.py`、`spec_results.json`）归档至 `experiments/`。

### P0（Gate 1，目标 01/01）：C4 Decompress + Compute 融合 Kernel 设计实现 & 并行 MaaS Trace 分析
- [ ] **C4 Decompress + Decode 融合 Kernel（核心 TODO）**：面向目标 GPU 平台（如 A100 / H100），重新设计并实现基于 C4 压缩格式的 **无损在线解压 + Shared-Base Grouped GEMV / Small-M Batched Decode GEMM** 融合算子（覆盖原生 Base + C4 与 ZipServ Base + C4 两种配置，验证 Bit-Exact 与 `K=1,2,4,8` 相对 `cuBLAS×K` 和 `ZipServ×K` 的实测加速）。
- [ ] **并行支线（MaaS Trace 分析）**：分析 FineServe / Azure / Bailian / BurstGPT 与 HuggingFace Hub 活跃谱系，提取同族并发度 $K$、热度偏斜/长尾突发、多跳分支占比、Decode 长度（$T \ge 5$）与热点漂移周期。

### P1（Gate 2，目标 01/29）：Prefill/Decode 全算子 + 单卡 vLLM 引擎
- [ ] 补齐 **C4 Decompress + Prefill（Large-M）及混合 Batch** 融合 Grouped GEMM，与 Decode 算子封装为统一 Dispatch。
- [ ] 接入 vLLM：落地 **Prefill & Decode 双向弹性物化缓存**（Layer 粒度，$O(1)$ 驱逐）、Lineage-Grouped Continuous Batching、单卡流量感知 Depth-1 Forest 选根。

### P2（Gate 3–4，02/11 – 04/02）：集群调度与全量评测
- [ ] 实现 `0.5%` 抽样经验差分图、次模放置、Delta-only 跨节点热迁移与 Materialized-Hit + Coalescing 路由。
- [ ] 4–8 卡集群 + 模拟器全量评测（对比 vLLM / gKSM / ZipServ / ServerlessLLM / DeltaZip），完成 Decode+Prefill 微基准、4 段消融与大尺寸泛化。
