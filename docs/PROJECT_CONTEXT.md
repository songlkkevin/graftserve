# GraftServe 研究定位与系统设计蓝图

## 1. 核心定位（General Lossless Multi-FT LLM Serving）

面向多租户同时服务大量**同基座微调 Checkpoint（通用覆盖 FFT / SFT / DPO / RLVR 及社区发布的任意微调权重，不依赖特定微调方式或适配器）**的场景，解决显存墙、冷启动慢与并发吞吐低的矛盾。

| 方案 | 在线推理 | 无损 (Bit-Exact) | 跨模型 FFT 去重 | 算子融合 / 并发加速 |
| :--- | :---: | :---: | :---: | :--- |
| **gKSM (ATC '26)** | 是 | 是 | 极弱（实测 `<1%`） | VMM 页映射 |
| **ZipLLM** | 否（仅存储） | 是 | 强（`zstd` 离线） | 无 |
| **DFloat11** | 是 | 是 | 无（单模型 ~30%） | 逐层解压写显存 |
| **DeltaZip / BitDelta** | 是 | **否（有损）** | 强 | 定制低比特算子 |
| **ZipServ (ASPLOS '26)** | 是 | 是 | 无（单模型 `11.26 bpw`） | 单模型 `ZipGEMM` |
| **GraftServe (本项目)** | **是** | **是** | **强（均摊 `5.68 bpw`，省 64.5%）** | **多模型 Shared-Base Grouped GEMV/GEMM** |

---

## 2. 三大核心挑战与系统设计

### 挑战 1：Kernel 级 Base + C4 压缩 Delta 在线解压与融合计算（TODO）
* **核心矛盾（Decode 带宽悖论）**：单模型跑非 Base 需同时读 `Base + Delta`；若 Base 不压则读流量 `(1+c)|W| > 1.0|W|`，Decode 反而慢于原生 cuBLAS。
* **系统目标**：
  1. **冻结的无损压缩基础**：T2（单调 ULP 模减 + ZigZag）+ C4（1-bit Bitmap 双档 `(b1, b2) ∈ {(0,4),(0,8),(2,6),(4,8)}` + Tile-local COO，均摊 `5.68 bpw`）。
  2. **在线解压融合算子（待面向目标平台设计实现）**：支持 **Multi-Model Shared-Base Grouped GEMV/GEMM**——并发服务同族 $K$ 个模型时共享一次 `W_base` 读取，消除额外权重写回，并完整覆盖 **Decode（`M=1` GEMV 与 `M>1` Batched Decode）**、**Prefill（Large-M）** 与 **Chunked Prefill + Decode 混合 Batch**。
  3. **叠加 Base 压缩**：支持原生 Base（16 bpw）与 ZipServ 无损压缩 Base（`11.26 bpw`），使 $K=2,4,8$ 理论 HBM 读流量较 `ZipServ×K` 再省 `24.8%–43.4%`。

### 挑战 2：单卡 Depth-1 Forest 与 Prefill/Decode 双向弹性物化
* **静态选根（Depth-1 Forest）**：严禁 Depth $\ge 2$（避免在线多路 Delta 链式解码）。基于两两压缩代价矩阵 $D_{ij}$ 与请求率 $\lambda_i$ 用设施选址模型选根——优先让热点变体做 Root（0 Delta 开销）；同卡跨谱系分支时按需保留多根。
* **动态加速（Elastic Materialization Cache，替代请求级换 Base）**：
  * **不直接换 Base**：换 Base 会导致卡内其余模型 Delta 全部失效重算。
  * **回本阈值极低**：写一份完整副本仅花 `1.0|W|`，每步 Decode 省 `c|W|`，生成 $T \ge 1/c \approx 4\text{--}5$ tokens 即回本。
  * **双模执行**：Canonical `Root + C4 Deltas` 只读常驻；空闲 KV 显存充裕时，在 **Prefill 或 Decode 阶段**（首步/长序列）按 **Layer 粒度**顺手物化热点模型走满速路径；KV 承压时 **$O(1)$ 直接 Drop** 回退 Fused Kernel，无需重算任何 Delta。仅在分钟/小时级长期流量漂移时异步 Macro Re-basing。

### 挑战 3：集群级谱系差分图放置与调度
1. **Empirical Delta Graph**：模型注册时抽样 `0.5%` 权重（`<100ms`）估算两两 C4 代价，不依赖人工元数据即可自动识别微调谱系分支。
2. **Lineage-Graph-Aware Submodular Placement**：以次模显存代价模型按谱系分支装箱，消除跨支 `+85%` 膨胀；热点分支超算力/KV 上限时按需跨卡复制 Root。
3. **Delta-only 亚秒级热迁移**：突发流量扩缩容优先调度至已驻留同分支 Base 的空闲 GPU，经 PCIe/NVLink/RDMA 仅传输 `~5.68 bpw` Delta（冷启动提速 `3×–5×`）。
4. **Materialized-Hit & Batch-Coalescing 路由**：优先命中 Root / 已物化 GPU；高负载走融合算子时，主动把同分支请求路由至同一活跃 GPU 凑大 Decode/Prefill 并发数 $K$。
