# GraftServe 当前进度与交接清单 (HANDOFF)

> 更新：2026-12-21 ｜ 目标：**NSDI '28 Spring（预计 2027.04 中下旬）**

[逐对压缩率](results/compression.csv) · [结论与选根对比](docs/EXPERIMENTS.md#1-同族模型两两差分) · [评测代码与复现](graftserve-code/compression/README.md)

## 1. 当前结论

1. **目标**是无损并发服务同基座的微调模型。全量微调时，页级精确去重通常低于 1%。
2. **变换**采用 T2（单调 ULP 模减 + ZigZag）。固定 rANS-64，相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 10.80% 和 8.94%。40 个有向模型对均为 T2 + ANS 最小，其次是 BitX + ANS，再次是 T2 + C4。
3. **在线算子**优先实现 C4 双档定长打包。每 256 个权重一块，便于独立解码。GPU 融合收益待测。
4. **单卡选根**保留 Depth-1。Qwen3 优先用官方后训练版，Llama 优先用 Instruct。无中间缓存时，单目标直接恢复所需差分最少。只考虑五模型存储时，Llama 的多层树能再节省 9.62% 的 T2 + ANS 差分字节。

## 2. 待办清单（按优先级）

### P0（Gate 1，目标 01/01）：C4 Decompress + Compute 融合 Kernel 设计实现 & 并行 MaaS Trace 分析
- [ ] **C4 Decompress + Decode 融合 Kernel（核心 TODO）**：面向目标 GPU 平台（如 A100 / H100），重新设计并实现基于 C4 压缩格式的 **无损在线解压 + Shared-Base Grouped GEMV / Small-M Batched Decode GEMM** 融合算子（覆盖原生 Base + C4 与 ZipServ Base + C4 两种配置，验证 Bit-Exact 与 `K=1,2,4,8` 相对 `cuBLAS×K` 和 `ZipServ×K` 的实测加速）。
- [ ] **并行支线（MaaS Trace 分析）**：分析 FineServe / Azure / Bailian / BurstGPT 与 HuggingFace Hub 活跃谱系，提取同族并发度 $K$、热度偏斜/长尾突发、多跳分支占比、Decode 长度（$T \ge 5$）与热点漂移周期。
  - [x] 同族请求并发的存在性已验证。Chutes 首小时中，DeepSeek-V3-Base 和 Mistral-Small-24B-Base-2501 各有两个不同 checkpoint 的生成请求重叠。已按模型导出 21,957 条调用。统计仅覆盖可核实的谱系和该小时的平台请求区间。[数据与复现方法](docs/EXPERIMENTS.md#4-chutes-首小时的同族请求并发) · [筛选后的 trace](experiments/traces/chutes_hour0_family_concurrency.parquet)
  - [x] 扩查两个后续小时。仅分片 22 的一小时即确认 7 个共同基座、18 个模型；DeepSeek 共同祖先下达到 `K=5`，Mistral 2501 同一基座下达到 `K=3`，另见 Qwen、Llama、GLM。各窗口独立导出并核验。[模型清单与统计](docs/EXPERIMENTS.md#5-chutes-后续时段的同族并发) · [分片 22](experiments/traces/chutes_s22_family_concurrency.parquet) · [分片 44](experiments/traces/chutes_s44_family_concurrency.parquet)

  - [x] 20B 以下生成模型已按全年调用与逐请求并发分别核实。全年至少 988 个模型名、643,253,338 次 API 调用。三个离散小时中共有 20 个小模型名收到生成请求，4 个 checkpoint 参与同族并发。Qwen3 8B、14B 两族均达到 `K=2`，分别重叠 2,959.60 秒和 3.27 秒。[实验与相关工作](docs/EXPERIMENTS.md#6-20b-以下模型的调用总量与同族并发) · [逐模型清单](experiments/traces/chutes_under20b_models.parquet) · [回放 trace](experiments/traces/chutes_under20b_family_concurrency.parquet)

### P1（Gate 2，目标 01/29）：Prefill/Decode 全算子 + 单卡 vLLM 引擎
- [ ] 补齐 **C4 Decompress + Prefill（Large-M）及混合 Batch** 融合 Grouped GEMM，与 Decode 算子封装为统一 Dispatch。
- [ ] 接入 vLLM：落地 **Prefill & Decode 双向弹性物化缓存**（Layer 粒度，$O(1)$ 驱逐）、Lineage-Grouped Continuous Batching、单卡流量感知 Depth-1 Forest 选根。

### P2（Gate 3–4，02/11 – 04/02）：集群调度与全量评测
- [ ] 实现 `0.5%` 抽样经验差分图、次模放置、Delta-only 跨节点热迁移与 Materialized-Hit + Coalescing 路由。
- [ ] 4–8 卡集群 + 模拟器全量评测（对比 vLLM / gKSM / ZipServ / ServerlessLLM / DeltaZip），完成 Decode+Prefill 微基准、4 段消融与大尺寸泛化。

## 3. 已完成验证

- [x] 两族各五个服务模型，全部 40 个方向独立编码。T2 + ANS、T2 + C4 和 BitX + ANS 各通过 9,600 个矩阵的逐位还原校验。只保留最新的整模型和线性层 bpw。
- [x] [H20 单卡 vLLM 首轮采集](docs/EXPERIMENTS.md#2-h20-单卡-vllm-首轮采集)完成。Qwen3-8B 形状、随机 BF16 权重、eager、B=1、S=512。四组 Linear 占 Prefill / Decode GPU kernel 累计时间的 88.33% / 71.32%。首选 Gate/Up 做微基准，Decode 单次均值 58.812 µs。未测融合加速。
  - **H20 基线补测已取消**。首轮数据保留用于定位算子热点。未做 eager 与 CUDA Graph 配对计时、Nsight Systems 回放分析或 Nsight Compute 的 Gate/Up DRAM 读量测量。[采集手册](https://github.com/songlkkevin/graftserve-code/blob/095800c05713f54e6ac9a1ee21c5a3af4f1e73c8/tools/H20_VLLM.md)
