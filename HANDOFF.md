# GraftServe 当前进度与交接清单 (HANDOFF)

> 2026-12-29 更新 ｜ **NSDI '28 Spring（预计 2027.04 中下旬）**

[H20 基座与任意变体](docs/EXPERIMENTS.md#10-h20-基座与任意变体子集) · [算子复现](graftserve-code/kernels/README.md#基座和任意变体子集) · [逐对压缩率](results/compression.csv) · [选根对比](docs/EXPERIMENTS.md#1-同族模型两两差分) · [压缩复现](graftserve-code/compression/README.md)

## 代码分支与复现

- 子模块 `324892e` 保存 [Qwen3-8B 权重分布调查](graftserve-code/experiments/q8_survey/README.md) 和 [14B、32B 全层统计](graftserve-code/experiments/qscale/README.md) 的复现工具。主仓库的 [8B 数据](results/q8_survey/) 与 [跨规模数据](results/qscale/) 包含抽样版本、直方图和逐层统计。
- [Direct12 + C 实验代码](graftserve-code/experiments/q8_gpu/DIRECT12_C.md)已在子模块 `8f7dede` 存档，涵盖单 FT 的 Compact 和 2–4 个 FT 的 MappedSet。当前关注常规组 S02、S04、S06、S07。此快照通过 CPU 回读和 22 个 Python 测试，未重新编译 CUDA 或运行 H20 测试。权重、样本清单和历史跑分另存。
- `main` 的 [Decode 代码](graftserve-code/kernels/README.md)按职责拆分。[codec/](graftserve-code/kernels/codec/) 负责打包和布局，[decode/](graftserve-code/kernels/decode/) 通过 `from decode import Engine`、`bank = engine.pack(base, variants)` 和 `bank.prepare_decode(xs, ids=ids)` 统一处理 17 种组合。仅基座走 Selective 的 K=1 特化，四变体走 Full，五模型按形状和行数选择路径。[baselines/](graftserve-code/kernels/baselines/) 包含 cuBLAS BF16、同序 Dense MMA、独立 Direct12 和可选 ZipServ 对照。仅 1–3 个变体有请求时，主线没有对应的联合算子。不要把独立打包的 Direct12 计作共享布局的回退。
- 主仓库 `decompress-kernel`（`3466eab`）固定子模块同名分支的 `20f335e`。分离布局、在线熵编码、位宽与 WGMMA 探索、旧诊断和报告脚本均可从这里取回。离线 `compression/` 和实验 CSV 继续保留。下文历史验证数量对应各自的实验版本。
- 从根目录执行 `make -C graftserve-code/kernels test-cpu`。进入 `graftserve-code/kernels/` 后以 `python3 -B -m benchmarks.<模块名>` 运行计时和报告脚本。H20 使用新的 `BUILD` 目录运行 `make -C graftserve-code/kernels -j3 test`。清理后的 `decode.so` 导出 `gs_reference`，与原库不能混用。

## 1. 当前结论

1. **目标**是无损并发服务同基座的微调模型。全量微调时，页级精确去重通常低于 1%。
2. **变换**采用 T2（单调 ULP 模减 + ZigZag）。固定 rANS-64，相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 10.80% 和 8.94%。40 个有向模型对均为 T2 + ANS 最小，其次是 BitX + ANS，再次是 T2 + C4。
3. **在线算子目标**是用[统一权重内存布局](docs/KERNEL_GOALS.md#统一权重内存布局)服务 **Base + 任意非空变体子集**。基座与每个入选变体都有真实请求，各自的行数可以不同。已复用 [v8 联合布局](graftserve-code/kernels/codec/layout.cu)的常驻字节，[选择性内核](graftserve-code/kernels/decode/selective.cu)按需读取差分。[Full](graftserve-code/kernels/decode/full.cu) 保留 v8 固定组合路径，可用 `bank.prepare_full` 强制选择。[早期分离布局计时](results/decode/r12/timings.csv) · [v8 计时](results/decode/joint/timings.csv)
4. **常驻与读量**按全部线性层核算。改用一份共享 Direct12 基座加四份 U8S，Qwen3 / Llama 五模型从 BF16 根的 44.65 / 51.13 GB 降至 41.42 / 47.86 GB。独立 Direct12 为 53.30 / 53.39 GB。低并发时仍须计入整份基座，常驻优势不保证单次投影少读。未测全模型服务时延。[逐投影字节](results/decode/rates.csv) · [分层容量](results/decode/capacity.csv)
5. **单卡选根**保留 Depth-1。Qwen3 优先用官方后训练版，Llama 优先用 Instruct。无中间缓存时，单目标直接恢复所需差分最少。只考虑五模型存储时，Llama 的多层树能再节省 9.62% 的 T2 + ANS 差分字节。

## 2. 待办清单（按优先级）

### P0（Gate 1，目标 01/01）在线解压与 Decode 融合

**仅基座 K=1 已接入。** `bank.prepare_decode([x0], ids=[0])` 直接使用同一份联合权重，覆盖四类投影和 1–8 行输入，无需重打包或全局输入工作区。H20 两族中层直接提交五轮的加速中位数为 1.244×，125/160 快于 cuBLAS，115/160 同时达到理想值的 80% 且严格超过 1.2×。O 仅 5/40 快于 cuBLAS，Llama 8 行 Down 未超过 1.2×。后续优先看这两处。K=1 单列，原 K=2–5 数据保持不变。[实现](graftserve-code/kernels/decode/selective.cu) · [计时](results/decode/base_only/launch.csv) · [读量](results/decode/base_only/traffic.csv)

**12 月 23 日主线。** 按[下一轮 Decode 计划](docs/KERNEL_GOALS.md#下一轮-decode-计划)从 Base + 1 个变体逐级优化到 Base + 4 个变体。K 为含基座的活跃模型总数，按同卡 `cuBLAS×K` 有效带宽的 95% 逐用例验收。暂停 A8 及异常区压缩。

**每个投影只打包一次。** 一份 Direct12 基座和四份 U8S 差分常驻，按请求读取入选差分。允许按 K 特化 kernel，所有组合共用同一布局，不为组合重排或复制权重。每族 15 种组合分别验收。

**H20 单卡进展。** `make` 和 [`bank.prepare_decode(x, ids=...)`](graftserve-code/kernels/README.md#基座和任意变体子集) 已支持 K=2–5。单独调用一次投影时直接复用 `cmd()`。在[同流、同地址五轮对照](results/decode/subset/launch5.csv)中，直接提交的 3,600 组 P50 和 P95 都比单独启动一张图低，P50 缩短中位数 5.216 µs。与同模式 cuBLAS 相比，直接提交 3,600/3,600 更快，加速中位数 1.538×，最低 1.248×。3,018/3,600 达到 95% 有效带宽，584/720 个用例五轮均达标。五模型基座 8 行、变体各 1 行时，O 已免去 320 KiB 临时输入。84 个编译实例无寄存器溢出。

**各模式分别计分。** 原单图主表中层加速中位数 1.446×，1,988/3,600 达标，366/720 个用例五轮均达标。单图同轮对照 720/720 快于分离布局，711/720 快于独立 Direct12。Nsight 不清缓存应用重放时，634/720 的硬件带宽比达到 95%，实测读量与基座、入选差分和输入的预算相差不到 0.6%。硬件计数独立列出。[实验记录](docs/EXPERIMENTS.md#10-h20-基座与任意变体子集) · [实测读写](results/decode/subset/traffic.csv)

**本轮优先通用路径。** 首、中、末层轮换 10,754/10,800 快于 cuBLAS，46 组慢例全部为 Qwen3 第 35 层基座与 Dolci 双路，Gate/Up 占 30 组，O 占 16 组。两者差分旁路比例均超过 99.85%。这些结果计入统计，暂不为单个模型或层增加专用分支。连续四投影 540/540 快于 cuBLAS，中位数 1.435×，四组输入相互独立。尚未验证真实服务端到端吞吐。[逐种子结果](results/decode/subset/cases.csv) · [图启动诊断](results/decode/subset/span.csv)

- [x] 两条编码路线都已实现从离线打包、逐位校验到融合 BF16 MMA。固定布局对比 C4、字节差分和异常旁路。熵编码对比双流、单流和联合 rANS。已运行 ZipServ 原版 GPU 内核和直接解码 ZipServ 压缩根的对照。
- [x] 额外的 Direct12 对照在两族中层全部 12 个双变体组合的单行和 8 行均快于 cuBLAS。四变体各 16 行时，Direct12 的 WGMMA 版本为 1.095× / 1.049×，32 行为 0.883× / 0.910×。这些结果尚未经过五种子复测。[调优记录](results/decode/trial_timings.csv)
- [x] 已在新 H20 完成 [存档中的 `--confirm`](graftserve-code/kernels/README.md#历史实验) 的两族五种子复测、首种子的 DRAM 计数及扩展版 1,142 项 memcheck。新环境的联合进程小规模检查未复现 715，旧环境的报错原因仍未确定。
- [x] v8 在四变体中层 Gate/Up、QKV、O、Down 各测五个种子，最低 η 为 96.34%。四类投影三层轮换 360/360、Gate/Up 长回放 12/12、附加对照 42/42 均达标。四投影连续放入同一张图，四变体和五模型共 60/60 达标，最低 95.93%。1,270 项逐位检查与原有 984 项设备回归通过，memcheck、synccheck 和 racecheck 均为零错误。
- [x] **统一布局覆盖 K=2–5。** 每族 4、6、4、1 种组合，测四类投影与每模型 1、2、4、8 行及两种反向的 8 行和 1 行混合。覆盖不同槽位顺序、输入更新和未入选差分被改写的检查。单投影中层、三层轮换、持续回放和连续图分别计分。
- [ ] **Base + 1（K=2）**。直接提交 674/960 达标，原单图主表 467/960。Qwen3 单行 `01:1` Gate/Up 直接提交 87.776 µs，η 中位数 95.02%，3/5 达标。优先处理双路 O，直接提交 57/240 达标。
- [ ] **Base + 2（K=3）**。直接提交 1,344/1,440 达标，原单图主表 840/1,440。优先处理 Gate/Up。
- [ ] **Base + 3（K=4）**。直接提交 776/960 达标，原单图主表 515/960。关注基座 1 行、变体各 8 行的 O 和 Gate/Up。
- [ ] **Base + 4（K=5）**。直接提交 224/240 达标，原单图主表 166/240。保留基座 8 行、其余各 1 行的专门路径，继续检查反向混合与等长 8 行。

**后续扩展，排在上述四个阶段之后。**

- [ ] [仅三个变体活跃的历史计时](docs/EXPERIMENTS.md#8-direct12-基座与-u8s-差分)保留作参考。若后续扩展到按矩阵选格式的调度，按基座也有请求的口径实测，只保留一份变体，另计首次物化和切换代价。补测第 2 层 Gate/Up 的 ZipServ 指数选档，该分支目前只有 CPU 校验。
- [ ] 扩大模型家族后，测试基座和更多不同变体同时有请求的真实组合。历史 `K=8` 用四个变体各复制一份，使用独立缓冲区和输入，仅作压力测试。

### P1（Gate 2，目标 01/29）：Prefill/Decode 全算子 + 单卡 vLLM 引擎
- [ ] 补齐 **大 M 的 Prefill 及混合批次** 融合 Grouped GEMM，与 Decode 算子封装为统一 Dispatch。
- [ ] 接入 vLLM：落地 **Prefill & Decode 双向弹性物化缓存**（Layer 粒度，$O(1)$ 驱逐）、Lineage-Grouped Continuous Batching、单卡流量感知 Depth-1 Forest 选根。

### P2（Gate 3–4，02/11 – 04/02）：集群调度与全量评测
- [ ] 实现 `0.5%` 抽样经验差分图、次模放置、Delta-only 跨节点热迁移与 Materialized-Hit + Coalescing 路由。
- [ ] 4–8 卡集群 + 模拟器全量评测（对比 vLLM / gKSM / ZipServ / ServerlessLLM / DeltaZip），完成 Decode+Prefill 微基准、4 段消融与大尺寸泛化。

## 3. 已完成验证

- [x] [H20 上的 ZipServ NCU 诊断](docs/EXPERIMENTS.md#72-zipserv-的-h20-内核瓶颈)。Qwen3-8B 第 18 层基座在 1 / 8 行、split-K 为 1 / 8 / 16 时完成[四投影逐核采集及清缓存对照](results/decode/zipserv/ncu.csv)。8 行 Gate/Up 的 8 档主核执行 1.352 亿条 warp 指令，指令发射达峰值的 76.74%，清缓存后 DRAM 吞吐仅达 11.66%。[五类位操作与重排](results/decode/zipserv/ncu_sass.csv)占指令数的 40.45%。优先压低融合解码的指令数和偏移依赖。Down 另需用分片补足线程块数。

- [x] [H20 上的 ZipServ 复测](docs/EXPERIMENTS.md#71-zipserv-在-h20-上的四投影复测)。Qwen3-8B 第 18 层五模型共 20 个矩阵逐位恢复。固定 split-K 为 8 时，[32 组单投影对照](results/decode/zipserv/timings.csv)均慢于 cuBLAS。仅基座时权重节省 28.99%，[扫描五档分片](results/decode/zipserv/splits.csv)后，按各投影最低 P50 求和，1 / 8 行仍为同轮 cuBLAS 的 4.16 / 4.12 倍。各投影分别计时，未测端到端时延。

- [x] **[原始 Qwen3-8B 全参微调抽样记录](docs/EXPERIMENTS.md#12-qwen3-8b-十份全参微调的差分分布)**　sgpu03 上按发布账号随机选十份，全部 36 层。基座指数分 16 档、固定主码加逐值后缀，原始位模减 / 有序 ULP / XOR 分别为 4.5808 / 4.5812 / 5.4046 bpw。两种减法都有 9 个模型的每一层低于 6.5，先继续预训练再微调的 FormalMath 为 9.63。既有 Fixed8 → Wide9 → U8S 为 8.089，7 个模型低于 6.5。保留 T2 作容量参照，原始模减可作为简化候选。本轮为 CPU 逐位回读与容量调查，尚未验证 H20 带宽。[逐层图](results/q8_survey/layers.svg) · [模型清单](results/q8_survey/models.json) · [复现](graftserve-code/experiments/q8_survey/README.md)

- [x] **[Qwen3-14B 和 32B 全层压缩统计](docs/EXPERIMENTS.md#13-qwen3-14b-与-32b-的-c-差分压缩率)**　sgpu03 上 4,416 个投影矩阵全部逐位回读。14B 十份平均 5.0081 bpw，10/10 达标。32B 的 S08 被核实线性权重全为 NaN，原抽样其余九份 6.7394 bpw。另加框外预登记备选 S11 后为 6.5085 bpw，7/10 达标，平均略高于 6.5。S09 的 15.834 bpw 包含在统计中。临时权重缓存已释放。本节只报告 CPU 统计。[汇总](results/qscale/totals.csv) · [14B](results/qscale/14/capacity.csv) · [32B](results/qscale/32/capacity.csv) · [方法](graftserve-code/experiments/qscale/README.md)

- [x] **[14B 和 32B 全层 ULP 分布](docs/EXPERIMENTS.md#131-qwen3-14b-与-32b-的全层-ulp-分布)**　sgpu03 重扫原版本，4,160 个有效投影与历史记录匹配。相对各自官方基座，[14B 十份](results/qscale/14/ulp.png)绝对 ULP 的 P50 / P90 / P99 为 0 / 5 / 57，超过 127 的占 0.458%。[32B 原抽样有效九份](results/qscale/32/ulp.png)为 1 / 20 / 336 和 2.132%，S09 贡献其中 70.75% 的超限值。S08 全 NaN 另列，加入备选 S11 后为 1 / 18 / 301 和 1.986%。[14B 逐模型](results/qscale/14/ulp_models.csv) · [32B 逐模型](results/qscale/32/ulp_models.csv) · [复现](graftserve-code/experiments/qscale/README.md#只统计有序-ulp-分布)

- [x] [Qwen3 三种规模的绝对 ULP 经验 CDF](docs/EXPERIMENTS.md#132-三种规模的绝对-ulp-累计分布)已按精确频数绘制。8B、14B、32B [原抽样有效模型](results/qscale/ulp_cdf.png)在 7 ULP 以内分别为 78.90%、93.18%、81.50%。另有[排除两个重尾样本的对照](results/qscale/ulp_cdf_sensitivity.png)。

- [x] [基座权重绝对值与大 ULP 的联合分布](docs/EXPERIMENTS.md#133-基座权重绝对值与大-ulp-的联合分布)已按同位置权重复扫。基座绝对值小于 2⁻¹⁰ 的位置在 [14B](results/qscale/14/ulp_magnitude.csv) 占 5.91%，覆盖 99.92% 的 >127 ULP 差分。在 [32B 原抽样有效九份](results/qscale/32/ulp_magnitude.csv) 占 5.23%，覆盖 48.25%。S09 单独为 29.32%，其余八份合并为 94.03%。[条件 CDF](results/qscale/ulp_magnitude.png) · [复现](graftserve-code/experiments/qscale/README.md#基座权重绝对值与大-ulp-的联合分布)

- [x] [小基座权重的空间局部性](docs/EXPERIMENTS.md#134-小基座权重的空间局部性)已在 sgpu03 扫描 8B、14B、32B 全层。14B 和 32B 第 1–5 层分别包含 50.79% 和 37.70% 的小权重，主要沿 MLP 通道形成[条纹](results/qscale/locality/windows.png)。保留每行小权重数打乱后，横向相邻命中率只差 0.03 个百分点以内。两组这五层仅占全部 >127 ULP 差分的 24.32% 和 10.90%。[逐层图](results/qscale/locality/layers.png) · [分块](results/qscale/locality/blocks.csv) · [复现](graftserve-code/experiments/qscale/README.md#小基座权重的空间局部性)

- [x] [大 ULP 的层间分布](docs/EXPERIMENTS.md#135-大-ulp-的层间分布)已从 sgpu03 存档按模型复核。14B 第 1–5 层贡献 24.32% 的 >127 ULP 差分，32B 第 0–4 层贡献 11.19%，第 43–52 层贡献 18.99%。覆盖一半分别需要至少连续 18/40 和 30/64 层。[逐模型图](results/qscale/locality/ulp_by_layer.png) · [窗口统计](results/qscale/locality/tail_concentration.csv)

- [x] [原始 C 与 4–7 位定长 ULP 主码](docs/EXPERIMENTS.md#136-原始-c-与定长-ulp-主码)按 8B、14B、32B 原抽样有效 10、10、9 份比较。补齐 8B S01 的 144 个投影后，C 实包分别为 7.0793、5.0081、6.7394 bpw。各规模最省的统一主码为 5、4、5 位，净码率为 7.2841、5.0918、6.9050 bpw。定长方案按例外另存 16 位估算，未实包或计时。[各模型与汇总](results/qscale/fixed_ulp.csv) · [复算](graftserve-code/experiments/qscale/fixed_ulp.py)

- [x] **2026-12-24 目录和接口调整后回归。** 在 H20 容器新目录核对 67 个源码及输入文件指纹，从头编译。53 项算子 CPU 测试、116 项独立 Direct12 / Dense MMA / cuBLAS 检查、1,270 项 Full 逐位检查和 498 张图上的 3,629 项 Selective 检查全部通过。另用 README 的 K=1–5 示例核对权重地址、输出顺序及 BF16 位模式。本地通过 8 项离线压缩测试，复算的 10 份历史 CSV 与原表逐字节一致。真实权重回归使用 `python3 -Bu -m benchmarks.subset_bench --out subset/check.jsonl --k 1 2 3 4 5 --rows 1 8 --controls --warmup 3 --samples 7`，两族中层四类投影共 256 个用例、784 条记录。两族的 Subset 报告和 Qwen3 第 18 层 O 的 Joint、两种启动方式报告均可生成。ZipServ 通过 Gate/Up 四变体 1 行和 8 行测试。短测只验证功能，性能数据沿用原实验。

- [x] [H20 基座和任意变体子集](results/decode/subset/README.md)已通过 106 项 CPU 单元测试、7,663 项 GPU 检查。memcheck、synccheck、racecheck 各跑 111 张图、725 项检查，均无错误。原始计时、Nsight CSV、命令和源码归档为本地 `gpu-runs/graftserve-h20-subset-20261223.tar.gz`。在空目录解压后运行 `bash verify.sh`，已核对 219 个文件指纹和全部八张表。

- [x] [H20 联合布局](docs/EXPERIMENTS.md#9-h20-四变体联合布局)逐位核对两族首、中、末层的四类投影，共 120 个投影矩阵、6,165,626,880 个 BF16 权重。v8 代码、计时和日志在本地 `gpu-runs/graftserve-h20-joint-v8-events-20261223.tar.gz`。v7 的 Nsight 应用重放 120/120 组实测显存带宽达到目标，最低 95.30%，保存在 `gpu-runs/graftserve-h20-joint-v7-20261223.tar.gz`。两份归档分别解压后运行 `bash verify.sh`。第 8 节单独保留 WeTerm 全层 10,064 条压缩记录与五种子计时。
- [x] sgpu03 仅用 CPU 校验 68 层、1,088 组变体投影的 12 种布局和 272 组根的两种布局。另逐位验证 1,360 个 ZipServ 投影，十个重叠投影的缓冲区和参数与 H20 一致。
- [x] WorkBuddy 的 H20 核验 210 份真实投影切片。主实验 586 条计时与 436 组硬件记录，扩展调优 788 条计时。轮换 24 个投影时，U8S 单行快于 cuBLAS 的有 21 个，8 行有 14 个。
- [x] 两族各五个服务模型，全部 40 个方向独立编码。T2 + ANS、T2 + C4 和 BitX + ANS 各通过 9,600 个矩阵的逐位还原校验。只保留最新的整模型和线性层 bpw。
- [x] [H20 单卡 vLLM 首轮采集](docs/EXPERIMENTS.md#2-h20-单卡-vllm-首轮采集)完成。Qwen3-8B 形状、随机 BF16 权重、eager、B=1、S=512。四组 Linear 占 Prefill / Decode GPU kernel 累计时间的 88.33% / 71.32%。首选 Gate/Up 做微基准，Decode 单次均值 58.812 µs。这次 vLLM 采集不含融合加速。
  - **H20 基线补测已取消**。首轮数据保留用于定位算子热点。该 vLLM 采集未做 eager 与 CUDA Graph 配对计时、Nsight Systems 回放分析或 Nsight Compute 的 Gate/Up DRAM 读量测量。[采集手册](https://github.com/songlkkevin/graftserve-code/blob/095800c05713f54e6ac9a1ee21c5a3af4f1e73c8/tools/H20_VLLM.md)
