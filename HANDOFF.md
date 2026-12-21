# GraftServe 当前进度与交接清单 (HANDOFF)

> 更新：2026-12-21 ｜ 目标：**NSDI '28 Spring（预计 2027.04 中下旬）**

[逐对压缩率](results/compression.csv) · [结论与选根对比](docs/EXPERIMENTS.md#1-同族模型两两差分) · [评测代码与复现](graftserve-code/compression/README.md)

## 1. 当前结论

1. **目标**是无损并发服务同基座的微调模型。全量微调时，页级精确去重通常低于 1%。
2. **变换**采用 T2（单调 ULP 模减 + ZigZag）。固定 rANS-64，相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 10.80% 和 8.94%。40 个有向模型对均为 T2 + ANS 最小，其次是 BitX + ANS，再次是 T2 + C4。
3. **在线算子**优先实现 C4 双档定长打包。每 256 个权重一块，便于独立解码。GPU 融合收益待测。
4. **单卡选根**保留 Depth-1。Qwen3 优先用官方后训练版，Llama 优先用 Instruct。无中间缓存时，单目标直接恢复所需差分最少。只考虑五模型存储时，Llama 的多层树能再节省 9.62% 的 T2 + ANS 差分字节。

## 2. 待办清单（按优先级）

### P0（Gate 1，目标 01/01）C4 在线解压与 Decode 融合
- [ ] **实现并验证共享基座的 C4 Decode 融合 Kernel**。确定目标 GPU 和 C4 显存布局，先做 `M=1` Grouped GEMV，再做 `M=2..32` Batched Decode Grouped GEMM。依次验证原生 BF16 Base + C4 和 ZipServ Base + C4 的权重逐位还原，测量 `K=1,2,4,8` 的有效带宽与耗时。Gate 1 的目标是在 `K=2,4,8` 时均快于 `cuBLAS×K` 和 `ZipServ×K`。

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
