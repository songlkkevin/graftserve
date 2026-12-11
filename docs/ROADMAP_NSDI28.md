# NSDI '28 Spring 投稿计划（18 周）

> 目标：**USENIX NSDI '28 Spring**（预计 2027.04 中下旬截稿，摘要提前 ~1 周；12 页正文上限）
> 原则：① **NSDI 强网络/集群闭环**（算子 + 弹性物化 + Delta-only 热迁移 + 集群 Trace SLO）；② **Decode（`M=1` GEMV + `M>1` Batched Decode）与 Prefill 全链路双覆盖**。

---

## 阶段排期与硬性 Gate（2026.12.12 – 2027.04.22）

### Phase 1：C4 Decode 解压融合 Kernel + 并行 MaaS Trace 分析（12/12 – 01/01，3 周）
- **W1（12/12–12/18）**：同步仓库与远端编码评测脚本；确定目标 GPU 平台（A100 / H100 等）并设计 C4 内存布局与打包器。
- **W2–W3（12/19–01/01）**：设计并实现 **C4 Decompress + Decode 融合 Kernel**（覆盖 `M=1` Grouped GEMV 与 `M_m ∈ {2..32}` Batched Decode Grouped GEMM，依次验证原生 Base + C4 与 ZipServ Base + C4）。
- **W1–W3 并行支线（Track B，MaaS Trace 独立分析）**：分析 FineServe / Azure / Bailian / BurstGPT 及 HuggingFace Hub 活跃谱系，提取 ① 同族并发度 $K$、② 热度偏斜与长尾突发、③ 多跳谱系占比、④ Decode 长度（$T \ge 5$）与热点漂移周期，直接供图 Section 2。
- **Gate 1（01/01）**：目标平台 Decode（`M=1` & `M>1`）有效带宽不崩塌，Bit-Exact 校验通过，`K=2,4,8` 实测反超 `cuBLAS×K` 与 `ZipServ×K`。

### Phase 2：Prefill/Decode 全算子 + 单卡 vLLM 引擎（01/02 – 01/29，4 周）
- **W4–W5（01/02–01/15）**：补齐 **C4 Decompress + Prefill（Large-M）及 Chunked Prefill+Decode 混合 Batch** 融合 Grouped GEMM，封装统一自动 Dispatch。
- **W6–W7（01/16–01/29）**：集成 vLLM，落地 Canonical Depth-1 Forest、Lineage-Grouped Continuous Batching、**Prefill & Decode 双向弹性物化缓存**（Layer 粒度 + $O(1)$ 驱逐）及流量感知选根。
- **Gate 2（01/29）**：单卡 vLLM 无损并发跑 5–10 个 FFT 模型，Decode TPOT、Prefill TTFT 与总吞吐全面胜出。

### 春节弹性缓冲期（01/30 – 02/10，~1.5 周）
- 定 12 页论文大纲与 Figure List；完成 Section 1–2 初稿；构造多租户集群回放 Trace（高偏斜、突发、流量漂移）。

### Phase 3：集群谱系调度与 Delta-only 热迁移（02/11 – 03/05，3.5 周）
- **W9（02/11–02/18）**：`0.5%` 权重抽样构建经验差分图（`<100ms`）+ 谱系感知次模放置与热点分支复制。
- **W10–W11（02/19–03/05）**：**Delta-only 亚秒级热迁移**（PCIe/NVLink/RDMA 仅传 C4 Delta）+ **Materialized-Hit & Batch-Coalescing 路由**（同时面向 Decode 与 Prefill 凑大 $K$）。
- **Gate 3（03/05）**：4–8 卡真实集群跑通多租户 Trace，大规模（32–128 GPU）模拟器就绪。

### Phase 4：全量对比评测、消融与泛化（03/06 – 04/02，4 周）
- **W12–W13（03/06–03/19）**：对比 5 基线（vLLM / gKSM / ZipServ / ServerlessLLM / DeltaZip 精度对比），测 TTFT/TPOT P50–P99、SLO 达成率、总吞吐、冷启动延迟与网络流量。
- **W14–W15（03/20–04/02）**：Decode（`M=1,4,8,16,32`）+ Prefill 微基准、4 段消融（C4 Kernel / 双向弹性物化 / 谱系放置 / Coalescing 路由）、补更大尺寸（14B/32B）或第三家族泛化；同步写 Section 3–6。
- **Gate 4（04/02）**：代码与数据冻结，全部图表定稿。

### Phase 5：定稿、模拟审稿与投稿（04/03 – 04/22，2.5 周）
- **W16（04/03–04/09）**：完成 12 页正文全稿。
- **W17（04/10–04/16）**：**摘要注册（~04/15）** + 2 轮严格 Mock Review 与针对性补实验。
- **W18（04/17–04/22）**：图表美化、双盲匿名检查，提前 24h 提交最终 PDF。

---

## 关键风险控制
1. **尽早锁定目标硬件**：Phase 1–4 Kernel 与主评测直接面向支持原生 BF16 Tensor Core 的目标平台（如 4–8 卡 **A100 / L40S / H100**）。
2. **Decode 全档位优先**：优先把 `M=1` 与 `M=2..32` Decode 做到贴近 Roofline；Large-M Prefill 做到接近原生（开销 `≤5%`）即可，避免过度微优化拖慢进度。
3. **双周校准**：1 月中旬若 Gate 1 遇阻，优先保核心 Decode 模板跑正，确保 NSDI 节奏不延期。
