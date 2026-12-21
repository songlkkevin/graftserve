# GraftServe 研究定位与系统设计蓝图

## 1. 核心定位（General Lossless Multi-FT LLM Serving）

面向多租户同时服务大量**同基座微调 Checkpoint（通用覆盖 FFT / SFT / DPO / RLVR 及社区发布的任意微调权重，不依赖特定微调方式或适配器）**的场景，解决显存墙、冷启动慢与并发吞吐低的矛盾。

[压缩评测](EXPERIMENTS.md#1-同族模型两两差分)覆盖 Qwen3-8B 和 Llama-3.1-8B 各五个模型，逐对测量同族模型之间的无损差分。在线推理和融合加速仍待 GPU 验证。

| 方案 | 在线推理 | 无损 (Bit-Exact) | 跨模型 FFT 去重 | 算子融合 / 并发加速 |
| :--- | :---: | :---: | :---: | :--- |
| **gKSM (ATC '26)** | 是 | 是 | 仅共享完全一致的页，FFT 模型通常低于 1%（离线模拟） | VMM 页映射 |
| **ZipLLM** | 否（仅存储） | 是 | 强（`zstd` 离线） | 无 |
| **DFloat11** | 是 | 是 | 无（单模型 ~30%） | 逐层解压写显存 |
| **DeltaZip / BitDelta** | 是 | **否（有损）** | 强 | 定制低比特算子 |
| **ZipServ (ASPLOS '26)** | 是 | 是 | 单模型压缩 | 单模型 `ZipGEMM` |
| **GraftServe (本项目)** | 待集成 | 是（离线验证） | 同族共享参考权重，逐模型保存 T2 差分 | Shared-Base Grouped GEMV/GEMM（待测） |

---

## 2. 三大核心挑战与系统设计

### 挑战 1：Kernel 级 Base + C4 压缩 Delta 在线解压与融合计算（TODO）
* **核心矛盾（Decode 带宽悖论）**：单模型跑非 Base 需同时读 `Base + Delta`；若 Base 不压则读流量 `(1+c)|W| > 1.0|W|`，Decode 反而慢于原生 cuBLAS。
* **系统目标**：
  1. **在线压缩格式**采用 T2（单调 ULP 模减 + ZigZag）和 C4 双档定长打包，每块 256 个权重，异常值用块内 COO。T2 + rANS 和 BitX + rANS 用于[离线压缩率对照](../results/compression.csv)。
  2. **在线解压融合算子（待面向目标平台设计实现）**：支持 **Multi-Model Shared-Base Grouped GEMV/GEMM**——并发服务同族 $K$ 个模型时共享一次 `W_base` 读取，消除额外权重写回，并完整覆盖 **Decode（`M=1` GEMV 与 `M>1` Batched Decode）**、**Prefill（Large-M）** 与 **Chunked Prefill + Decode 混合 Batch**。
  3. **叠加 Base 压缩**。若同批只有 $K$ 个变体，理想情况下基座只读一次，权重读流量与分别执行 ZipServ 的比值为 $(B+\sum_i D_i)/\sum_i Z_i$。其中 $B$ 为基座成本，$D_i$ 为变体的 C4 增量，$Z_i$ 为各变体独立使用 ZipServ 的成本。同批包含根模型请求时，根模型无需再读一份 Delta，应单独计算。

**当前限制**。差分表只计权重编码。基座实际读取次数、解码开销、KV 占用和端到端吞吐仍需测量。

### 挑战 2：单卡 Depth-1 Forest 与 Prefill/Decode 双向弹性物化
* **静态选根（Depth-1 Forest）**。单卡每个变体直接引用一个根，在线恢复只解一份差分。多层树可能节省存储，但会引入多级解码依赖。[逐对压缩率](../results/compression.csv)提供每条边的成本，结合请求率选根，跨谱系分支时可保留多根。
* **动态加速（Elastic Materialization Cache，替代请求级换 Base）**：
  * **不直接换 Base**：换 Base 会导致卡内其余模型 Delta 全部失效重算。
  * **物化阈值**。在原生 BF16 基座、单变体 Decode、忽略其他流量的假设下，写一份完整副本花 `1.0|W|`，每步节省 `c|W|`，阈值为 $T \ge 1/c$。实际决策还需考虑并发共享和 KV 占用。
  * **双模执行**：Canonical `Root + C4 Deltas` 只读常驻；空闲 KV 显存充裕时，在 **Prefill 或 Decode 阶段**（首步/长序列）按 **Layer 粒度**顺手物化热点模型走满速路径；KV 承压时 **$O(1)$ 直接 Drop** 回退 Fused Kernel，无需重算任何 Delta。仅在分钟/小时级长期流量漂移时异步 Macro Re-basing。

### 挑战 3：集群级谱系差分图放置与调度
1. **Empirical Delta Graph**：模型注册时抽样 `0.5%` 权重（`<100ms`）估算两两 C4 代价，不依赖人工元数据即可自动识别微调谱系分支。
2. **Lineage-Graph-Aware Submodular Placement**。按谱系分支和显存成本放置模型，热点分支超过算力或 KV 上限时按需跨卡复制根。
3. **Delta-only 亚秒级热迁移**：突发流量扩缩容优先调度至已驻留同分支 Base 的空闲 GPU，经 PCIe/NVLink/RDMA 仅传输变体增量。迁移体积按整份权重的增量估算，冷启动提速需在集群实测。
4. **Materialized-Hit & Batch-Coalescing 路由**：优先命中 Root / 已物化 GPU；高负载走融合算子时，主动把同分支请求路由至同一活跃 GPU 凑大 Decode/Prefill 并发数 $K$。
