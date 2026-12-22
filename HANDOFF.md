# GraftServe 当前进度与交接清单 (HANDOFF)

> 更新：2026-12-22 ｜ 目标：**NSDI '28 Spring（预计 2027.04 中下旬）**

[H20 融合实验](docs/EXPERIMENTS.md#7-h20-共享基座的-decode-融合投影) · [算子复现](graftserve-code/kernels/README.md) · [逐对压缩率](results/compression.csv) · [选根对比](docs/EXPERIMENTS.md#1-同族模型两两差分) · [压缩复现](graftserve-code/compression/README.md)

## 1. 当前结论

1. **目标**是无损并发服务同基座的微调模型。全量微调时，页级精确去重通常低于 1%。
2. **变换**采用 T2（单调 ULP 模减 + ZigZag）。固定 rANS-64，相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 10.80% 和 8.94%。40 个有向模型对均为 T2 + ANS 最小，其次是 BitX + ANS，再次是 T2 + C4。
3. **在线算子**已在 H20 上跑通定长 ULP 与多种 rANS 的解压、恢复和融合投影。共享根优先尝试 U8S 与按 tile 相邻调度。中层 Gate/Up 四变体各一行时达到 cuBLAS 有效带宽的 91.3% / 93.9%。rANS 适合冷权重。小 K 优先评估独立压缩 Direct12。[五轮复测](results/decode/repeats.csv)
4. **常驻与读量**按全部线性层核算。改用一份共享 Direct12 基座加四份 U8S，Qwen3 / Llama 五模型从 BF16 根的 44.65 / 51.13 GB 降至 41.42 / 47.86 GB。独立 Direct12 为 53.30 / 53.39 GB。低并发时仍须计入整份基座，常驻优势不保证单次投影少读。未测全模型服务时延。[逐投影字节](results/decode/rates.csv) · [分层容量](results/decode/capacity.csv)
5. **单卡选根**保留 Depth-1。Qwen3 优先用官方后训练版，Llama 优先用 Instruct。无中间缓存时，单目标直接恢复所需差分最少。只考虑五模型存储时，Llama 的多层树能再节省 9.62% 的 T2 + ANS 差分字节。

## 2. 待办清单（按优先级）

### P0（Gate 1，目标 01/01）在线解压与 Decode 融合

**12 月 22 日第二轮主线是 Direct12 基座 + U8S。** 基座按 12 位主码与异常区无损恢复后再加差分，不再做预测基座。WeTerm 的 H20 使用 CUDA 12.8，前一轮数据单独保留。全层 10,064 条记录都已逐位验证。固定宽度中 Qwen3 的 7 位、Llama 的 9 位容量最低，8 位在中层的解压更快。新内核按两个变体一组，预读下一组主码，同时消费本组的异常、输入与权重。H20 写回版已通过 624 项检查，统一流水线与多种子计时待核验。

[算子目标](docs/KERNEL_GOALS.md)以 Decode 为主，按同卡受带宽限制的 `cuBLAS×K` 标定目标时间。冻结版 U8S 四变体各一行时，Qwen3 第 18 层为 219.0 对 251.0 µs，Llama 第 16 层为 290.1 对 294.0 µs。Llama 后续编译版有约 1%–2% 的回退，按持平处理。**Gate 1 尚未全面达标。**

- [x] 两条编码路线都已实现从离线打包、逐位校验到融合 BF16 MMA。固定布局对比 C4、字节差分和异常旁路。熵编码对比双流、单流和联合 rANS。已运行 ZipServ 原版 GPU 内核和直接解码 ZipServ 压缩根的对照。
- [x] 额外的 Direct12 对照在两族中层全部 12 个双变体组合的单行和 8 行均快于 cuBLAS。四变体各 16 行时，Direct12 的 WGMMA 版本为 1.095× / 1.049×，32 行为 0.883× / 0.910×。这些结果尚未经过五种子复测。[调优记录](results/decode/trial_timings.csv)
- [x] 已在新 H20 完成 [`--confirm`](graftserve-code/kernels/README.md#历史同构建复测) 的两族五种子复测、首种子的 DRAM 计数及扩展版 1,142 项 memcheck。新环境的联合进程小规模检查未复现 715，旧环境的报错原因仍未确定。
- [ ] 固定共享 Direct12 + U8S 内核的参数，复测两族单行、非等长和多行，比较 DRAM 实测读写量与同输入 cuBLAS 和独立 Direct12。确认紧凑异常区的速度代价。
- [ ] 实测 K=3 与按矩阵选格式的调度。优先处理 Qwen3 第 35 层 Dolci 的 Gate/Up、Down、O。只保留一份变体，另计首次物化和切换代价。补测第 2 层 Gate/Up 的 ZipServ 指数选档，该分支目前只有 CPU 校验。
- [ ] 测试八个不同变体的真实组合。现有 K=8 是四个变体各复制一份，使用独立缓冲区和输入，只能作压力测试。

### P1（Gate 2，目标 01/29）：Prefill/Decode 全算子 + 单卡 vLLM 引擎
- [ ] 补齐 **大 M 的 Prefill 及混合批次** 融合 Grouped GEMM，与 Decode 算子封装为统一 Dispatch。
- [ ] 接入 vLLM：落地 **Prefill & Decode 双向弹性物化缓存**（Layer 粒度，$O(1)$ 驱逐）、Lineage-Grouped Continuous Batching、单卡流量感知 Depth-1 Forest 选根。

### P2（Gate 3–4，02/11 – 04/02）：集群调度与全量评测
- [ ] 实现 `0.5%` 抽样经验差分图、次模放置、Delta-only 跨节点热迁移与 Materialized-Hit + Coalescing 路由。
- [ ] 4–8 卡集群 + 模拟器全量评测（对比 vLLM / gKSM / ZipServ / ServerlessLLM / DeltaZip），完成 Decode+Prefill 微基准、4 段消融与大尺寸泛化。

## 3. 已完成验证

- [x] sgpu03 仅用 CPU 校验 68 层、1,088 组变体投影的 12 种布局和 272 组根的两种布局。另逐位验证 1,360 个 ZipServ 投影，十个重叠投影的缓冲区和参数与 H20 一致。
- [x] WorkBuddy 的 H20 核验 210 份真实投影切片。主实验 586 条计时与 436 组硬件记录，扩展调优 788 条计时。轮换 24 个投影时，U8S 单行快于 cuBLAS 的有 21 个，8 行有 14 个。
- [x] 两族各五个服务模型，全部 40 个方向独立编码。T2 + ANS、T2 + C4 和 BitX + ANS 各通过 9,600 个矩阵的逐位还原校验。只保留最新的整模型和线性层 bpw。
- [x] [H20 单卡 vLLM 首轮采集](docs/EXPERIMENTS.md#2-h20-单卡-vllm-首轮采集)完成。Qwen3-8B 形状、随机 BF16 权重、eager、B=1、S=512。四组 Linear 占 Prefill / Decode GPU kernel 累计时间的 88.33% / 71.32%。首选 Gate/Up 做微基准，Decode 单次均值 58.812 µs。这次 vLLM 采集不含融合加速。
  - **H20 基线补测已取消**。首轮数据保留用于定位算子热点。该 vLLM 采集未做 eager 与 CUDA Graph 配对计时、Nsight Systems 回放分析或 Nsight Compute 的 Gate/Up DRAM 读量测量。[采集手册](https://github.com/songlkkevin/graftserve-code/blob/095800c05713f54e6ac9a1ee21c5a3af4f1e73c8/tools/H20_VLLM.md)
