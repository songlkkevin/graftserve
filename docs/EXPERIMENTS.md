# GraftServe 实验记录

> 第 7–11 节保留测量时的配置和结果。清理前的实现、分离布局对照和诊断工具在代码子模块 `decompress-kernel`（`20f335e`）。从父仓库执行 `git -C graftserve-code show decompress-kernel:kernels/README.md` 可查看历史命令。当前支持的算子和测试见[主线说明](../graftserve-code/kernels/README.md)。

<a id="同族模型两两-t2-与-rans-全层差分"></a>

## 1. 同族模型两两差分

[逐对压缩率 CSV](../results/compression.csv) · [模型清单](../graftserve-code/compression/models.json) · [代码与复现](../graftserve-code/compression/README.md)

**同用 rANS 时，T2 的差分在全部 40 个方向都小于 BitX。** 改用 C4 双档定长打包后，T2 在全部 40 个方向都大于 BitX + ANS。三种方案的排序在线性层和整模型上均一致。

| 家族 | 统计范围 | T2 + ANS | T2 + C4 双档定长 | BitX + ANS |
|---|---|---:|---:|---:|
| Qwen3-8B | 整模型 | **5.0236** | 5.9752 | 5.6319 |
| Llama-3.1-8B | 整模型 | **6.3488** | 7.2919 | 6.9722 |
| Qwen3-8B | 线性层 | **5.2413** | 6.2011 | 5.8788 |
| Llama-3.1-8B | 线性层 | **6.3720** | 7.3223 | 6.9994 |

每行是同族 20 个方向的平均差分位数（bpw，越低越好），不计参考权重。每个方向按元素数加权。线性层包括每层的七个投影，整模型还包括词嵌入、输出头和原样保存的归一化向量。相对 BF16 的压缩倍数为 `16 / bpw`。

**变换与编码。** T2 对 BF16 做单调 ULP 模减与 ZigZag，BitX 拆分指数和符号尾数的异或值。固定双流 rANS-64，T2 相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 **10.80%** 和 **8.94%**。T2 + C4 相对 BitX + ANS 分别多 **6.10%** 和 **4.58%**。C4 每 256 个权重可独立定位，rANS 每组 32,768 个。C4 的独立访问粒度更小，实际融合速度见[第 7 节](#7-h20-共享基座的-decode-融合投影)。

### 直接差分与多跳差分

**恢复单个目标时优先直接差分。** 固定参考 A 和目标 C，假设中间权重 B 尚未物化。三种编码在两族的 360 组比较中都满足 `D(A,C) < D(A,B) + D(B,C)`，其中 D 为整模型差分字节数。因此任意多跳路径都可以缩短。直接差分只需解一份增量，也避免了中间权重的重建依赖。

**保存全部五个模型时，多层树能复用边。** 每族枚举 625 种单根方案，分别取 5 个星形、500 棵多层分支树和 120 条链中的最小值。下表按四份差分总量计算，单位 GB（十亿字节），不含等大的 BF16 根。若根也压缩，需另计各候选根的成本。

| 家族 | 编码 | 单层直接差分 | 多层分支树 | 链式 |
|---|---|---:|---:|---:|
| Qwen3-8B | T2 + ANS | 18.1725 | 18.1725 | 18.3647 |
| Qwen3-8B | T2 + C4 | 21.9467 | 21.9464 | 22.1044 |
| Qwen3-8B | BitX + ANS | 20.4542 | 20.4542 | 20.6543 |
| Llama-3.1-8B | T2 + ANS | 23.4332 | 21.1801 | 21.3272 |
| Llama-3.1-8B | T2 + C4 | 27.2491 | 24.5609 | 24.7500 |
| Llama-3.1-8B | BitX + ANS | 25.5876 | 23.3663 | 23.5054 |

- **Qwen3** 的最优单层根是官方后训练版 Qwen3-8B。四个微调版各自也都以它为参考最省。T2 + ANS 的最优多层树仅再省 14,574 字节。
- **Llama** 的最优单层根是 Instruct。OpenScholar 接近 Instruct，Hermes 和 Twin 更接近 Guard。T2 + ANS 最优分支树比最优单层少 2.2532 GB（9.62%），链式少 8.99%。单卡在线推理仍采用单层，以限制解压依赖深度。

### 实测范围与复核

2026-12-21 在 `sgpu03` 上用 CPU 运行。Qwen3-8B（36 层）取官方后训练版、Dolci、Guard、Agent、Shisa。Llama-3.1-8B（32 层）取 Instruct、Guard、Hermes、Twin、OpenScholar。未纳入预训练版和历史 R1。36 个权重分片的 SHA-256 全部通过。每个方向独立编码，每种方法逐位还原 `20 × 254 + 20 × 226 = 9,600` 个矩阵，零错误。

先前的 72 个方向覆盖了本表全部 40 个 T2 + ANS 方向。另两种编码此前各有 4 个同口径结果。本次补齐 72 项，已有 48 项的整模型与线性层结果均与旧表一致。仅保存最新逐对压缩率，未落盘差分权重。

<a id="h20-单卡-vllm-首轮采集"></a>

## 2. H20 单卡 vLLM 首轮采集

2026-12-18，单卡 NVIDIA H20，vLLM 0.13.0、PyTorch 2.9.0+cu128、驱动 535.247.01。使用 Qwen3-8B 形状的**随机 BF16 权重**，TP=1、单模型、B=1、S=512，Attention 后端为 `FLASH_ATTN`。同步 eager 模式，CUDA Graph、前缀缓存和异步调度关闭。Prefill 在一步内处理 512 个输入 token 并采样首个输出，随后做 8 步 Decode。此轮用于确定原生算子路径和热点，未执行 C4 或 ZipServ。

| 指标 | Prefill | Decode |
| --- | ---: | ---: |
| 关闭 profiler 的引擎单步中位数，5 批 | 67.141 ms | 11.833 ms |
| 5 批单步值的最小值至最大值 | 59.627–131.055 ms | 11.490–18.574 ms |
| 单独抓取的 GPU kernel 数 / 步 | 516 | 552 |
| GPU kernel 累计时间 / 步 | 66.849 ms | 6.353 ms |
| 四组投影合计 / 步，含 split-K 归约 | 59.051 ms（88.33%） | 4.531 ms（71.32%） |
| 其中 Gate/Up | 29.822 ms（44.61%） | 2.117 ms（33.33%） |
| 其中 Down | 16.020 ms（23.96%） | 1.246 ms（19.61%） |
| 其中 QKV | 7.727 ms（11.56%） | 0.725 ms（11.41%） |
| 其中 O | 5.483 ms（8.20%） | 0.443 ms（6.97%） |
| Attention 范围，含 KV 写入 | 1.998 ms（2.99%） | 0.641 ms（10.09%） |

**时间口径。** 预热 2 批，每个计时批的 Decode 取 8 步的平均值，再对 5 个批次取中位数。引擎耗时含主机及同步，不含分词、排队或网络。另一次有 profiler 的执行记录了 1 步 Prefill 和 8 步 Decode，表内百分比均以同阶段全部 GPU kernel 累计时间为分母。Decode 从首个 kernel 开始到末个结束的跨度除以 8 为 **30.346 ms**，与独立计时相差很大。其间有 11 处超过 2 ms 的相邻 kernel 间隔。采集前可见的八张卡均有非零利用率快照，尚无法判断测试期间的资源竞争程度。不可将两轮相减推算 CPU 开销或直接推算服务加速比。

**调用核对。** 依照 CUDA correlation ID 匹配 CPU 端 launch 和 GPU 事件，4,932 个 kernel 全部匹配。再用 `External id` 和 `aten::mm` 输入形状独立核对每步 144 个层内投影及一次 LM head。每层 Prefill 有 14 个 kernel、Decode 有 15 个，各有 12 个层外 kernel。每层 QKV、O、Gate/Up、Down 在 Prefill 合计 5 个 kernel，Down 使用 split-K 和单独归约。Decode 合计 6 个，QKV 也使用 split-K 和单独归约。其余模块或层外操作中有 10 个 kernel/步没有模块标签，分别占累计时间的 0.05% 和 0.47%。

**第一个算子候选。** Decode 的 Gate/Up 和 O 使用同名 `nvjet_tst_64x8_64x16_2x1_v_bz_TNT`，但 grid 分别是 2×39×1、2×32×1，均值分别为 58.812 和 12.303 µs。Gate/Up 的输入为 [1, 4096]，权重为 [24576, 4096]。192 MiB 除以 58.812 µs 得到约 3.42 TB/s 的有效权重带宽，实际 DRAM 读取量仍需 Nsight Compute 验证。Prefill 同一投影走 `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT`，均值 828.385 µs，中位数 744.258 µs。Prefill 的 K 归一化另有一次 2212.166 µs 的异常长调用，同形状中位数仅 5.120 µs。

**复现和材料。** 在 [采集代码 095800c](https://github.com/songlkkevin/graftserve-code/tree/095800c05713f54e6ac9a1ee21c5a3af4f1e73c8) 根目录运行 `bash tools/h20.sh pilot --dummy-qwen3`。原包和 trace 保存在本地忽略的 `gpu-runs/`。提交号、两份采集脚本的 SHA-256、原包摘要与逐批时间见 [summary.json](../experiments/forward_kernel_trace/summary.json)。[逐层发射顺序及资源](../experiments/forward_kernel_trace/layer_sequence.csv) · [按投影合并归约](../experiments/forward_kernel_trace/projections.csv) · [各模块](../experiments/forward_kernel_trace/scopes.csv) · [完整 kernel 名称](../experiments/forward_kernel_trace/kernels.csv) · [CPU 发射 API](../experiments/forward_kernel_trace/launch.csv)

## 3. gKSM 在 FFT 模型上的去重率

绝大多数全量微调（FFT）模型的页级精确去重率低于 1%。

## 4. Chutes 首小时的同族请求并发

在 Chutes 生产 trace 的起始一小时内，观测到两组有公开基座依据的 checkpoint 同时有请求在途。取相对时间 `[0, 3600 s)` 内开始的全部 203,856 条 API 调用。71 个端点中，发布者的映射表给出了 19 个端点的模型名，覆盖 186,867 条调用。以下结果是可确认的下界，单小时样本用于验证存在性。[Chutes 固定版数据](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/tree/85722e694bf7bb8a5a5ccdf70424fa5998372467)

| 共同基座 | 同时在途的不同 checkpoint | 纳入判定的生成请求 | 与同族另一模型有重叠的请求 | 小时内有重叠的墙钟时间 | 保留的全部调用 |
| --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek-V3-Base | DeepSeek-R1、DeepSeek-V3 | 20,600 | 20,600 | 3,597.360773 s（99.93%） | 21,789 |
| Mistral-Small-24B-Base-2501 | Dolphin3.0-Mistral-24B、Mistral-Small-24B-Instruct-2501 | 161 | 36 | 69.201817 s（1.92%） | 168 |

**并发判定。** 同一基座下至少两个不同 checkpoint 的生成请求在 `[started_at, completed_at)` 内有正时长交集，即计为 `K ≥ 2`。同模型的多个请求只占一个模型名额。扫描时把请求截在小时末，按墙钟时间取并集。判定要求 chat/completion（含 stream）、正时长和已记录的正输出 token 数。记录反映平台请求在途；同卡共置、同批 Decode 和可实现的加速仍需引擎验证。

**可逐行核对的例子。** Mistral Instruct 的请求 `13227` 在第 230.896383–263.314578 秒，其间 Dolphin 的请求 `14296` 在第 249.933009–254.853308 秒完成，两者重叠 4.920299 秒。DeepSeek-R1 的请求 `3` 与 V3 的请求 `99` 重叠 2.162527 秒。

**谱系依据。** DeepSeek 报告给出初版 V3 的基座及后训练流程，R1 模型卡明确列出 V3-Base。此次映射只收录有依据的模型对。`DeepSeek-V3-0324` 的发布说明描述了与上一版的关系，但未明确指认其起始权重，因此将该端点留在未判定集合。[V3 技术报告](https://arxiv.org/abs/2412.19437) · [R1 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-R1#deepseek-r1-models) · [0324 发布说明](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324)

Dolphin 发布者和 Mistral 均列出相同的 2501 基座。trace 的名称分别为 `cognitivecomputations/Dolphin3.0-Mistral-24B` 和 `unsloth/Mistral-Small-24B-Instruct-2501`。端点按发布者提供的模型名解析，trace 未记录部署权重的哈希。[Dolphin 谱系](https://huggingface.co/dphn/Dolphin3.0-Mistral-24B#model-tree-for-dphndolphin30-mistral-24b) · [Unsloth 模型卡](https://huggingface.co/unsloth/Mistral-Small-24B-Instruct-2501) · [Mistral 模型卡](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501)

### 导出与复现

[Parquet 回放数据](../experiments/traces/chutes_hour0_family_concurrency.parquet)保留上述四个模型在该小时开始的全部 21,957 条原始调用、原始列、顺序和跨小时的真实结束时间。新增 `model_name`、`base_model`、`overlaps_family_peer` 三列。最后一列为 `true` 的 20,636 条有直接重叠，`false` 的 125 条可判定且未遇到另一已核实的同族模型，空值的 1,196 条未满足判定条件。只回放直接重叠请求可筛选 `overlaps_family_peer = true`。已逐列比对原始投影，并用另一个模型请求的起止时间独立核对全部重叠标记和两族重叠时长。

使用 Python 3.12、PyArrow 20.0.0，在项目根目录运行以下命令。前两个参数分别指向固定版本的[首个请求分片](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/resolve/85722e694bf7bb8a5a5ccdf70424fa5998372467/data/trace/train-00000-of-00045.parquet)与[模型映射表](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/resolve/85722e694bf7bb8a5a5ccdf70424fa5998372467/data/chute_models.parquet)。分片按到达时间排序，首行组覆盖到相对 04:39:41，后续行组的起点均在首小时之后。

```sh
python graftserve-code/experiments/chutes_family_overlap.py \
  train-00000-of-00045.parquet chute_models.parquet \
  experiments/traces/chutes_hour0_family_concurrency.parquet
```

原始数据由 William Nixon、Jon Durbin、Florian Standhartinger、Haryadi S. Gunawi、Juncheng Yang 发布。本仓库的派生 trace 对原数据做了时间及模型筛选，并添加谱系与重叠标记。[原论文](https://arxiv.org/abs/2608.13573) · [数据授权 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### 四个公开数据源能否用于判定同族请求并发

| 公开数据 | 核对结果 |
| --- | --- |
| FineServe | 逐一读取四个公开回放 CSV 的实际表头，只有 token 长度、延迟、时间戳、架构和规模。模型清单无法把桶内的某一行关联到 checkpoint。[回放文件](https://github.com/hihiztc1/FineServe/tree/main/datasets/replay) · [模型清单](https://github.com/hihiztc1/FineServe/blob/main/metadata/model.md) |
| Azure LLM Inference 2023/2024 | Code 和 Conversation 记录调用时间与输入、输出 token 数，缺少逐请求模型标识及完成时间。[2023 字段](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md#schema) · [2024 字段](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md#schema) |
| 百炼 | Qwen KVCache trace 给出会话与到达时间，场景标签无法建立 checkpoint 谱系或还原结束时间。ServeGen 的在线负载文件提供到达率及分布。另查 Alibaba xMaaS，其 `model_id/base_id` 可关联实例，公开的日、五分钟及小时统计粒度不足以判定逐请求重叠。[Qwen 回放格式](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) · [ServeGen](https://github.com/alibaba/ServeGen#data-structure) · [xMaaS 字段](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-maas/docs/schema.md) |
| BurstGPT | 新版有提交时间和耗时，模型标签仅区分 ChatGPT（GPT-3.5）和 GPT-4。缺少能证明共享权重基座的 checkpoint 对。[公开字段](https://github.com/HPMLL/BurstGPT#schema) |

## 5. Chutes 后续时段的同族并发

首小时的两组结果只覆盖当时核实的四个模型。为检查还有哪些模型参与同族并发，按请求分片序号选中间和末尾两个分片（从 0 起编号的 22 和 44），各取首行组中第一个完整分钟起的连续一小时。沿用第 4 节的请求区间和模型级筛选规则，各窗口独立判定，仅观察在窗口内开始的请求。

| 分片 | 距 trace 起点的时间（天从 0 起） | 全部调用 | 有模型名的端点 / 观测端点 | 确认参与并发的基座 / 模型 | 导出调用 |
| --- | --- | ---: | ---: | ---: | ---: |
| 22 | 第 173 天 04:04–05:04 | 979,983 | 87 / 134 | 7 / 18 | [278,681](../experiments/traces/chutes_s22_family_concurrency.parquet) |
| 44 | 第 354 天 21:06–22:06 | 466,557 | 89 / 135 | 1 / 2 | [61](../experiments/traces/chutes_s44_family_concurrency.parquet) |

**第 173 天这一小时的实测结果。** 峰值 `K` 数不同 checkpoint。墙钟时长按对应条件取并集。下表的共同基座包含已公开的直接基座或共同祖先。第 354 天的样本只有 Mistral Small Instruct 和 DeepHermes 在已核实映射中重叠，共 7.43 秒。匿名端点、权重来源未核实的端点及仅凭 `-TEE`、`-turbo` 后缀推测的别名均未纳入。三个离散窗口给出可复查的存在性下界，无法据此估计全年比例。

| 共同基座 | 参与同族并发的模型 | 峰值 K | 至少两个同时在途（秒） | 达到峰值（秒） |
| --- | --- | ---: | ---: | ---: |
| DeepSeek-V3-Base | V3、R1、MAI-DS-R1-FP8、V3.1、V3.1-Terminus | 5 | 3,599.96 | 3,589.54 |
| Mistral-Small-24B-Base-2501 | Mistral Small Instruct 2501、Dolphin3.0、DeepHermes-3-Mistral-24B-Preview | 3 | 3,517.28 | 1,264.00 |
| Qwen3-8B-Base | Qwen3-8B、DeepSeek-R1-0528-Qwen3-8B | 2 | 2,959.60 | 2,959.60 |
| GLM-4-32B-0414 | GLM-4-32B-0414、GLM-Z1-32B-0414 | 2 | 2,100.00 | 2,100.00 |
| Llama-3.3-70B-Instruct | DeepSeek-R1-Distill-Llama-70B、Shisa-v2-Llama3.3-70B | 2 | 1,593.01 | 1,593.01 |
| Qwen2.5-72B | Qwen2.5-72B-Instruct、Kimi-Dev-72B | 2 | 1,042.85 | 1,042.85 |
| Qwen3-14B | Qwen3-14B、Hermes-4-14B | 2 | 3.27 | 3.27 |

DeepSeek 的五个模型跨两条后训练分支。MAI 在 R1 上继续训练，V3.1 与 Terminus 使用 V3.1-Base，该基座从原始 V3 基座继续训练。Mistral 的新增模型 DeepHermes 直接声明 2501 Base。这些依据支持共同权重谱系，跨分支的 C4 压缩成本仍需单独实测。[MAI](https://huggingface.co/microsoft/MAI-DS-R1-FP8) · [V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) · [Terminus 谱系](https://huggingface.co/deepseek-ai/DeepSeek-V3.1-Terminus/raw/main/README.md) · [DeepHermes 谱系](https://huggingface.co/NousResearch/DeepHermes-3-Mistral-24B-Preview/raw/main/README.md)

8B 蒸馏版和 Llama 70B 蒸馏版分别按学生模型的起始权重归类。Kimi-Dev 与 Qwen Instruct 共用 Qwen2.5-72B。Hermes-4-14B 和 GLM-Z1 各自与其直接基座同时在途。[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/README.md) · [R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) · [R1-Distill-Llama-70B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B) · [Shisa](https://huggingface.co/shisa-ai/shisa-v2-llama3.3-70b/raw/main/README.md) · [Kimi-Dev](https://huggingface.co/moonshotai/Kimi-Dev-72B/raw/main/README.md) · [Qwen2.5-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/raw/main/README.md) · [Hermes-4-14B](https://huggingface.co/NousResearch/Hermes-4-14B/raw/main/README.md) · [GLM-Z1](https://huggingface.co/zai-org/GLM-Z1-32B-0414/raw/main/README.md)

**复核与复现。** 分片 22 的窗口开始后 0.952016 秒，五条 DeepSeek 同族请求（`60009054992`、`60009054994`、`60009055036`、`60009055126`、`60009055313`）同时在途。另用每个模型的在途区间并集独立复核峰值及持续时长，逐行核对重叠标记和原始列。数据版本、许可及列定义见第 4 节。使用该节相同的模型映射表和脚本，对 `train-00022-of-00045.parquet` 传入 `--window-start-us 14961840000000`，对 `train-00044-of-00045.parquet` 传入 `--window-start-us 30661560000000`。[固定版本分片](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/tree/85722e694bf7bb8a5a5ccdf70424fa5998372467/data/trace)

## 6. 20B 以下模型的调用总量与同族并发

Chutes 全年有 **988 个可核实为 20B 以下的生成模型名**至少收到过一次 API 调用，合计 **643,253,338 次**。在第 4、5 节的三个离散小时，20 个小模型名收到 444,790 次生成调用。4 个不同 checkpoint 有可验证的同族请求重叠，分属 Qwen3 8B 和 14B 两族。下表的模型数均在对应时段内去重。[全年逐模型清单](../experiments/traces/chutes_under20b_models.parquet) · [Chutes 原始数据](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/tree/85722e694bf7bb8a5a5ccdf70424fa5998372467)

| 观测范围 | 有调用的小模型名 | 这些模型的全部 API 调用 | 其中 chat / completion 调用（含 stream） | 确认参与同族并发的 checkpoint |
| --- | ---: | ---: | ---: | ---: |
| 全年 | 988 | 643,253,338 | 全年汇总未分方法 | 未逐请求扫描全年 |
| 首小时 | 7 | 723 | 723 | 0 |
| 第 173 天所取一小时 | 18 | 443,925 | 443,670 | 4 |
| 第 354 天所取一小时 | 7 | 397 | 397 | 0 |
| 三个窗口合并 | 20 | 445,045 | 444,790 | 4 |

**全年分母。** 将作者的月度调用表按 `chute_id` 求和，逐端点与作者另一张全年表交叉核对。两者在全部 9,174 个活跃端点上一致，合计 6,122,413,756 次调用。其中能通过发布者目录关联模型名的有 3,922 个端点、3,851 个不同名称，覆盖 5,744,391,654 次调用。随后按原始名称合并端点。988 是按可核实名称计的下界，另有匿名端点和无法核实规模的模型。[作者月度调用表](https://github.com/HarvardMadSys/chutes_workload/blob/dad9a641e0c8ae54b1e9704a1e9a254063b02fb1/data/paper/cache/monthly_requests_tokens_by_model.parquet) · [全年端点调用表](https://github.com/HarvardMadSys/chutes_workload/blob/dad9a641e0c8ae54b1e9704a1e9a254063b02fb1/data/paper/cache/model_requests_vs_users.parquet) · [端点目录](https://huggingface.co/datasets/harvardMadsys/chutes_metadata/blob/85722e694bf7bb8a5a5ccdf70424fa5998372467/data/chute_models.parquet)

**参数量与别名。** 用 trace 中的名称匹配公开模型仓库，在清单中固定每个仓库的 revision，核对语言生成架构、原生浮点主权重文件和 safetensors 各 dtype 的元素数。筛选条件为总数严格小于 200 亿，MoE 也按全部权重计。单独发布的适配器、无法从完整浮点权重核实规模的量化版本均未纳入。988 个名称对应 **933 组不同的主权重文件指纹**。指纹是将根目录中 `model.safetensors` 或 `model-NNNNN-of-NNNNN.safetensors` 按文件名排序，对每行“文件名、空格、LFS SHA-256、换行”串联后再取 SHA-256。重新分片可能改变指纹，且 trace 中没有历史部署的权重哈希。

例如，全年有 **25 个被调用的模型名**在模型卡中直接声明 `Qwen/Qwen3-1.7B-Base`，共 355,888 次 API 调用。这 25 个名字的公开版本只对应 **2 组**主权重文件指纹（23 个名字一组、2 个一组）。三个窗口中实际调用的 20 个小模型名对应 19 组指纹，其中 Rayon Labs 与 Samoline 发布的七个权重分片逐一相同。并发统计按不同 checkpoint 计数。[Rayon Labs 固定版本](https://huggingface.co/rayonlabs/Gradients-Instruct-8B/tree/6d6c7fe3cc293a7d3a2a0ad8aa4f98841c68dbed) · [Samoline 固定版本](https://huggingface.co/samoline/e9729fda-9a6b-44ee-a717-7afdc47f0da8/tree/bd42e3520189033b45e96c65a5d1a57686ab1940)

### 逐模型调用与并发

两族的重叠均出现在第 173 天的观测小时。Qwen3-8B-Base 一族峰值为 2，重叠累计 2,959.600126 秒（该小时的 82.21%）。Qwen3-14B 一族峰值同为 2，重叠累计 3.274640 秒（0.09%）。按第 4 节的在途区间判定，只将输出 token 数为正的有效生成请求计入重叠。五个活跃的 `GANGodfather/Affine-PESR*` 小模型在公开版本中均为 Qwen3 架构，缺少能定位到共同起始权重的依据，故只计入调用总数。这些数据反映平台请求在途，无法定位到同一 GPU 或同一个 Decode 批次。

| 共同基座 | 收到调用的 checkpoint | 该名称全年 API 调用 | 三窗口全部 API 调用 | 三窗口与同族另一模型直接重叠的请求 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-8B-Base | Qwen/Qwen3-8B | 12,678,877 | 404 | 370 |
| Qwen3-8B-Base | deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | 46,273,959 | 8,897 | 7,598 |
| Qwen3-14B | Qwen/Qwen3-14B | 40,395,619 | 4,030 | 13 |
| Qwen3-14B | NousResearch/Hermes-4-14B | 11,014,775 | 76 | 2 |

[小模型并发回放 trace](../experiments/traces/chutes_under20b_family_concurrency.parquet)按三个窗口的并集选择模型。文件保留上述四个模型在这三个窗口开始的全部 **13,407 条调用**，其中分片 22 有 13,333 条、分片 44 有 74 条。7,983 条与同族伙伴直接重叠，4,382 条可判定但没有直接重叠，另有 1,042 条不满足生成区间判定条件。原始列、顺序和结束时间均保留，`trace_shard` 标明窗口。源数据的相对时钟在窗口间有间隔。数据署名与许可见第 4 节。

逐模型清单含名称、公开仓库、revision、参数量、架构、权重文件指纹、声明的直接基座，以及全年和各样本的调用次数。复算时从清单读取固定的模型元数据，其余计数、重叠标记和 trace 都从作者的汇总表和原始分片重建。在项目根目录运行以下命令，输入文件版本同第 4、5 节。

```sh
python graftserve-code/experiments/chutes_small_models.py \
  experiments/traces/chutes_under20b_models.parquet chute_models.parquet \
  monthly_requests_tokens_by_model.parquet train-00000-of-00045.parquet \
  train-00022-of-00045.parquet train-00044-of-00045.parquet --output-dir /tmp/chutes-under20b
```

### 相关工作如何构造 trace

| 工作 | 请求时间、内容与模型身份的来源 |
| --- | --- |
| gKSM | 单机实验选定 Qwen3-8B、Qwen2.5-7B、GLM-4-9B、Llama3-8B 等家族及变体，从 ShareGPT 采样提示词，每个实例按泊松过程发送 0.5–4 请求/秒。集群实验另回放源自阿里云 Serverless 的匿名 Pod 级 trace。文中每个客户端最多 32 个并发请求，这个数的单位是请求。[实验设置 §4.1](https://arxiv.org/pdf/2610.25219#page=9) · [集群 trace §4.4](https://arxiv.org/pdf/2610.25219#page=12) |
| DeltaServe | 取得 Nutanix 生产推理服务的一段 20 分钟流量，另生成两种 1 分钟突发负载。评测统一部署 Llama 3-8B，另训练一个 rank-16 LoRA。生产 trace 提供到达节奏，论文的这项实验没有给出生产中被调用的同族 checkpoint 数。[实验设置 §4.1](https://arxiv.org/html/2607.28848v1#S4.SS1) |
| DeltaZip | 从 LMSYS Chatbot Arena 采样提示和回答，模型选择使用均匀分布、Zipf 分布或 Azure Serverless Functions 代理 trace。默认 32 个待服务变体是实验配置，可用于可控回放。[工作负载 §6.1](https://anakli.inf.ethz.ch/papers/deltazip.pdf#page=10) · [复现实验仓库](https://github.com/eth-easl/deltazip-ae) |

## 7. H20 共享基座的 Decode 融合投影

> 本节保留首轮 WorkBuddy 结果。当前实现、容量与 H20 时延见[第 8 节](#8-direct12-基座与-u8s-差分)。不跨软件环境拼接加速比。

[历史实验入口](../graftserve-code/kernels/README.md#历史实验) · [主实验计时](../results/decode/timings.csv) · [五轮复测](../results/decode/repeats.csv) · [硬件计数器](../results/decode/traffic.csv) · [后续调优](../results/decode/trial_timings.csv) · [逐矩阵字节数](../results/decode/rates.csv) · [分层容量](../results/decode/capacity.csv)

**2026-12-22，单卡，TP=1。** 两条路线均已完成真实 BF16 权重打包、逐位恢复和在寄存器内融合乘加。当前建议保留 ULP 字节差分做共享存储，给小 K 和异常密集层保留独立压缩的选项。熵编码适合冷权重。现有 rANS 投影的解码开销还抵消了节省的读量。没有达到所有 K 和行数均快于原生 BF16 的目标。

### 四个真实变体各一行

Qwen3-8B 第 18 层 Gate/Up 为 [24576,4096]，根为官方后训练版，变体为 Dolci、Guard、Agent、Shisa。Llama-3.1-8B 第 16 层为 [28672,4096]，根为 Instruct，变体为 Guard、Hermes、Twin、OpenScholar。根没有自己的请求。每个变体有独立的、固定种子生成的 BF16 输入。

冻结配置为 BF16 根、四值一组的定向 ULP 字节差分 U8S、每个 CTA 服务一个模型、输入维分为四段、内循环展开四次、相同根 tile 的各模型 CTA 相邻。各轮预热 20 次，随机交替回放 CUDA Graph 101 次。下表取种子 1221 至 1225 各自统计量的中位数。加速比和 η 先按轮计算，不能用表列的两个中位数直接相除复算。

| 家族 | cuBLAS×4 P50 | 逻辑读写量 BF16 → 融合 | 带宽目标时间 | U8S P50 / P95 | 有效带宽 BF16 → 融合 | η | 加速比与五轮范围 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 251.04 µs | 805.54 → 642.41 MB | 200.20 µs | 219.04 / 227.30 µs | 3.209 → 2.933 TB/s | 91.3% | **1.145×**（1.138–1.149） |
| Llama | 293.98 µs | 939.79 → 870.58 MB | 272.34 µs | 290.08 / 299.33 µs | 3.197 → 3.001 TB/s | 93.9% | **1.013×**（1.013–1.015） |

η = (Q_fused / T_fused) / (Q_ref / T_ref)。Q 只给同一块共享根计一次读量，另计活跃差分、索引、对齐、查表、输入和输出。迟到的异常加载、重复读根、临时张量均消耗时间，不能抬高有效带宽。独立采集的 `cross` 对照中，Qwen3 和 Llama 的 cuBLAS DRAM 吞吐分别达峰值的 83.9% 和 81.1%，SM 吞吐为 13.3% 和 6.9%，符合带宽受限的判断。U8S 的实际 DRAM 读取为 643.74 和 872.15 MB，写入为 2.23 和 2.11 MB。实测 DRAM 读写和逻辑 Q 分开列，硬件计数中还会出现缓存回写。

**Llama 的小幅领先对编译版本敏感。** 后续增加内核和参数后，三组同样的 G=1、S=4、U=4 U8S 分别测到 295.9–298.8 µs，同轮 cuBLAS 为 292.4–293.4 µs。Qwen3 仍为 1.11–1.12×。两版反汇编的加载次序有别，现有实验不能分离编译器、候选交替顺序和时钟的全部影响。Llama 单行应按接近持平处理。

### 两条路线的速度和空间

下表用 `codec` 固定对照的同一组 31 次计时。bpw 是该投影四份差分的有效位数，不含共享根。时间是整组端到端 GPU 投影 P50，包含在线重排、解码、乘加及必要归约。各列用同轮 cuBLAS 作基准。C4 和 rANS 使用通用归约路径，字节布局可用 CTA 内归约，表中体现各自完整实现的成本。

| 方案 | Qwen3 bpw | Qwen3 µs | Llama bpw | Llama µs |
|---|---:|---:|---:|---:|
| cuBLAS×4 | — | 252.3 | — | 293.5 |
| C4 分档定长 | 5.702 | 1814.8 | 6.867 | 2115.9 |
| rANS 高低字节双流 | 5.119 | 2224.4 | 6.177 | 2660.7 |
| rANS 单字节表 | **4.935** | 1352.1 | **6.138** | 1629.6 |
| rANS 联合 2 个值 | 5.962 | 777.9 | 9.084 | 914.5 |
| rANS 联合 4 个值 | 6.416 | 568.6 | 9.998 | 679.7 |
| rANS 联合 8 个值 | 8.123 | 503.6 | 12.258 | 605.7 |
| U8 位图旁路 | 8.974 | 302.6 | 10.768 | 400.9 |
| U8P 八值指针 | 9.448 | 225.1 | 13.035 | 310.3 |
| **U8S 四值指针** | 8.759 | **218.0** | 10.821 | **287.4** |
| U8S 逐模型执行 | 8.759 | 412.3 | 10.821 | 488.6 |
| U8S 全量还原再调 cuBLAS | 8.759 | 1141.9 | 10.821 | 1245.4 |
| ZipServ×4，输入补至 8 行 | — | 1357.0 | — | 1549.1 |

以 Qwen3 为例，单字节 rANS 实读 453.3 MB，DRAM 和 SM 吞吐分别为 8.5% 和 75.5%。U8S 实读 643.7 MB，却能把 DRAM 吞吐提高到 74.9%。后续寄存器 rANS 把每 8 个值的联合符号放入两个交替状态，省去补码和 warp 扫描。在同轮 `regfair` 的单行对照中，Qwen3 从 504.7 降至 360.5 µs，Llama 从 621.6 降至 462.9 µs。差分扩大到 8.69 和 14.18 bpw，目前不选作在线默认格式。

### 根怎样复用

固定 S=4、U=2、四变体各一行，仅改变一个 CTA 处理的模型数 G 和网格顺序。每格为实际 DRAM 读取 MB / P50 µs。

| 家族与次序 | G=1 | G=2 | G=4 |
|---|---:|---:|---:|
| Qwen3 按模型遍历 | 1247.6 / 360.8 | 845.0 / 283.8 | 643.7 / 310.5 |
| Qwen3 同根 tile 相邻 | **643.8 / 224.4** | 643.7 / 243.9 | 643.7 / 310.9 |
| Llama 按模型遍历 | 1576.7 / 452.9 | 1106.9 / 349.6 | 872.0 / 354.1 |
| Llama 同根 tile 相邻 | **872.2 / 290.6** | 872.1 / 298.2 | 872.0 / 354.2 |

G=1 时改变 CTA 次序就能把根的 DRAM 读取压到接近一份，符合 L2 跨块复用的预期。G=4 虽然在块内显式共享，实读量几乎相同，耗时更长。U8S 逐模型执行和全量物化都没有利用好这种复用。物化还需额外分配 805.3 / 939.5 MB 的 BF16 目标权重，单行融合版的显式全局临时张量为 0 B。

**ZipServ 对照**固定在 [f69cea9](https://github.com/xxyux/ZipServ/tree/f69cea959005222bed64fc847bc3fcdcca32a904)。调用上游三位图 GPU 还原和 MM 内核。CUDA 12.1 兼容改动限于 CPU 打包时读取 BF16 位模式。上游 MM 的最小行数为 8，补行和复制计时，split 部分和采用 BF16。先在 Qwen3 扫描 split 1、2、4、8、16，主表固定 8。原生 8 行时，ZipServ×4 为 1351.1 / 1546.6 µs。这里只比较这一版本和形状，不代表所有独立压缩算子。

另一个对照将上游压缩根直接接入自研解码器（存档 `kernels/zip_root.cuh`）。沿用 64×64 块内的分区索引、三个指数位图和两条数据流。每个 warp 用 popcount 和前缀和定位普通值与例外，再把恢复的 BF16 对交给 MMA。Qwen3 根从 201.33 MB 降至 142.90 MB，G=4 同用通用 U8S 时，BF16 根的 433.5 µs 增至 961.9 µs。Llama 同组从 728.0 增至 1370.1 µs。压缩根能省读量，当前直接解析位图的成本较高。

### 后续调优与回退边界

**独立压缩对照改变了选择。** Direct12 省掉常见指数中的四个固定位，例外保存完整 BF16，每个模型独立编码，复用同一套 MMA、输入打包和归约。在 `side12` 的单轮固定配置中，四变体各一行分别为 200.0 / 236.3 µs，达到同轮 cuBLAS 的 1.256× / 1.241×。这部分速度收益来自独立压缩，不能归功于共享根。下表为额外调优的两组统一配置，未跨多组取最小值。

| 每模型行数 | 配置 | Qwen3 Direct12 / cuBLAS µs | 加速比 | Llama Direct12 / cuBLAS µs | 加速比 |
|---|---|---:|---:|---:|---:|
| 1 | 预取 S4 U8 | 196.5 / 251.4 | 1.280× | 234.9 / 294.5 | 1.253× |
| 8 | 预取 S4 U8 | 205.4 / 254.8 | 1.241× | 245.1 / 297.6 | 1.214× |
| 16 | WGMMA 64 列 U8 | 233.8 / 256.1 | 1.095× | 288.1 / 302.2 | 1.049× |
| 32 | WGMMA 64 列 U8 | 305.3 / 269.6 | 0.883× | 352.4 / 320.7 | 0.910× |

输入按原始 BF16 直接异步搬到共享内存，WGMMA 的四个 warp 共享 X。实现见 存档 `kernels/hopper.cu`，矩阵描述符遵循 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor)。表中调优点各采样 31 次，side12 各采样 51 次，另有参数扫描，尚无配套硬件计数器和五种子复测。

**共享根要达到什么带宽才能追平独立压缩？** 固定 `load` 单行 S4 U8，用同轮 cuBLAS 标定。Direct12 在两族的 η 为 97.0% / 95.8%。对任一候选，追平所需的 η 等于其带宽目标时间除以 Direct12 实测时间。以下均为逻辑字节换算。

| 家族 | A8 / Direct12 逻辑 MB | A8 / Direct12 P50 µs | A8 目标时间 µs | A8 实测 η → 追平所需 η |
|---|---:|---:|---:|---:|
| Qwen3 | 541.67 / 610.45 | 230.94 / 196.48 | 169.07 | 73.2% → 86.0% |
| Llama | 753.25 / 717.94 | 293.41 / 234.94 | 236.04 | 80.4% → 100.5% |

首轮 A8 在 Qwen3 上需要把时间缩短约 14.9% 才能追平独立 Direct12。Llama 即便达到同轮 cuBLAS 的有效带宽，仍然要多搬约 35 MB。该路线已停止开发。

- **K=2，无根请求。** 中层 Gate/Up 两族各 6 个配对，BF16 根 + U8S 单行全部慢于 cuBLAS。Qwen3 的逻辑读写量已达稠密的 1.026–1.069 倍，Llama 为 1.140–1.212 倍。Llama 的 Hermes + Twin 实读 570.5 MB，η 达 102.5%，仍要 180.0 µs 对 152.2 µs。Direct12 在同样 12 对上单行加速 1.154–1.159× / 1.200–1.220×，8 行 1.105–1.110× / 1.162–1.180×。
- **K=4，U8S。** 五轮中位数在 Qwen3 的 2、4、8 行及 [1,2,4,1] 分别为 1.095、1.093、1.086、1.093×，Llama 为 0.960、0.959、0.952、0.961×。轮换首、中、末三层的 Gate/Up、Down、QKV 和 O 后，单行快于同轮 cuBLAS 的投影数为 10/12 和 11/12，8 行为 9/12 和 5/12。含根请求另计，根加三个变体同块、单行时分别为 1.190× 和 0.893×。
- **K=1 与 32 行。** 单变体 Direct12 的单行加速比为 0.965× / 1.044×。优先复用已有的 BF16 权重。32 行目前也应优先使用热 BF16。若需先物化，须计入首次还原成本。
- **K=8 仅作合成压力测试。** 四变体各复制一遍，使用独立权重缓冲和输入。U8S 单行为 1.250× / 1.093×，8 行为 1.161× / 1.020×，不能据此判定八个真实模型达标。

### 常驻容量与活跃读量

**五个模型的常驻容量。** sgpu03 仅用 CPU，覆盖 Qwen3 全部 36 层与 Llama 全部 32 层。每层按 Gate/Up、Down、QKV、O 拼接。下表合计每族一根四变体的所有线性投影，单位为十进制 GB，不含词嵌入、输出头、归一化、KV 缓存和工作区。GPU 时延只测了选定层和形状。

| 家族 | 五份 BF16 | BF16 根 + 单表 rANS | BF16 根 + U8S | A8 | 五份 Direct12 | 五份 ZipServ | 按矩阵选 A8 或 Direct12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 69.458 | 30.664 | 44.652 | 41.541 | 53.304 | 49.757 | 41.332 |
| Llama | 69.793 | 35.093 | 51.129 | 47.921 | 53.390 | 49.477 | 47.915 |

A8 把根拆成 8 位预测值、低位和异常区。变体按预测值计算定向 ULP 差，只有根自己有请求时才读校正区。常驻五模型时，A8 相对 Direct12 分别省 **22.1% / 10.2%**，相对 ZipServ 省 **16.5% / 3.1%**。初次只抽首、中、末三层会低估 Qwen3 的常驻收益。

末列每个变体投影只保留一种表示。Qwen3 第 35 层 Dolci 的 Gate/Up、O 各接近 23.98 bpw，Down 为 17.71 bpw，改用约 12.14 bpw 的 Direct12 共省 208.9 MB。Llama 仅第 0 层 Twin 的 QKV 选择 Direct12，省 6.9 MB。这里按实有码流估算，尚无混合调度的 GPU 计时。

**根没有请求时的活跃权重。** 四变体都活跃时，Qwen3 的 A8 / Direct12 / ZipServ 分别读 37.798 / 42.643 / 39.805 GB，Llama 为 44.154 / 42.698 / 39.575 GB。不同格式的输入输出相同，表中只比较权重。每格前一项是逐投影比较的胜数，后一项先固定变体组合，再把全部线性层相加。相等不计胜。

| A8 比 Direct12 少读的组合 | 两个变体 | 三个变体 | 四个变体 |
|---|---:|---:|---:|
| Qwen3 逐投影 / 全层合计 | 19/864 · 0/6 | 565/576 · 4/4 | 141/144 · 1/1 |
| Llama 逐投影 / 全层合计 | 0/768 · 0/6 | 0/512 · 0/4 | 13/128 · 0/1 |

Qwen3 的六个双变体组合用 Direct12 少读 0.26–1.84 GB。三个变体后，四种组合换 A8 少读 1.42–2.42 GB。Llama 四变体全活跃时，A8 仍比 Direct12 多读 1.46 GB。**同一份常驻布局未必适合每个活跃集合。** 切换布局须计入额外副本或重打包成本。K=3 只有字节核算，不能据此推断 GPU 加速。

**全层验证。** [1,088 组变体投影](../results/decode/rates.csv)各编码 11 种差分和 Direct12，每种布局校验 55,700,357,120 个目标权重。另对 [272 个根投影](../results/decode/capacity.csv)校验两种压缩布局。共 13,600 次编码还原，逐位零差异。三层抽样的 1,200 条不同布局记录与全层结果逐字节数一致。

ZipServ 另用上游 CPU 打包函数编码 1,360 个投影，独立解码器逐位校验通过，计入三位图、两条数据流、索引、对齐和预取保护区。Qwen3 第 2 层 Gate/Up 的五个模型出现不连续的高频指数，使用[上游连续区间选择](https://github.com/xxyux/ZipServ/blob/f69cea959005222bed64fc847bc3fcdcca32a904/kernel_benchmark/utils.h#L566-L679)后通过。这个分支只做了 CPU 校验。中层十个矩阵的字节数、指数起点和两种最大块尺寸与 H20 记录一致。

### 证据范围

所有 GPU 实测都在 WorkBuddy 的同一张 H20 上完成。NVCC 12.1.105、PyTorch 2.1.2+cu121、78 SM，预装 cuBLAS 在独立 BF16 程序触发 SIGFPE 后，仅测试进程使用独立的 cuBLAS 12.6.4.1。210 份输入切片 SHA-256 全部匹配。主实验 46 个进程共 586 条记录、32,686 次计时。另 28 个 Nsight Compute 任务从 1,438 次 kernel 启动汇总出 436 组同参数、同二进制的读写记录。后续调优单列 6 个构建版本、22 个任务、788 条记录、28,564 次计时。离线开销见[主实验](../results/decode/offline.csv)和[调优](../results/decode/trial_offline.csv)，各投影完整缓冲区大小见[主实验](../results/decode/catalog.csv)和[调优](../results/decode/trial_catalog.csv)。

权重导出按 16 位位模式比较。主实验同序归约用 BF16 数值相等检查，后续 A8 及预取、WGMMA 的真实权重计时还检查了输出位模式。相对 FP32 参考，全部主实验最大相对 L2 为 0.002387，自研融合投影最大为 0.001735，均低于 0.004。最大绝对误差为 0.12138 以内，每项均通过 0.01 × max|参考| + 10⁻⁶。冻结版自研核的 834 项检查在 Compute Sanitizer memcheck 下为零错误。包含 WGMMA 的扩展版通过 1,142 项常规 GPU 检查，未完成该版 memcheck。上述结果不含激活、注意力、服务调度或端到端吞吐。

早期把 PyTorch、cuBLAS 和 ZipServ 放在同一进程做 memcheck 时，校验 cuBLAS 输出阶段报告 CUDA 715（非法指令），未定位到具体内核。单独运行 ZipServ 的 8 组 memcheck 用例为零错误。正式计时均通过数值检查。联合进程的 memcheck 仍需复查。

### 7.1 ZipServ 在 H20 上的四投影复测

2026-12-29，WeTERM 单卡 H20（GPU 6，78 SM），驱动 535.247.01，CUDA 12.8，cuBLAS 120803，PyTorch 2.6.0a0+ecf3bae40a.nv25.01。复用 [ZipServ 对照](../graftserve-code/kernels/README.md#zipserv-对照)的已有构建，上游版本 `f69cea9`。Qwen3-8B 第 18 层取真实 BF16 权重，0 为基座，1–4 依次为 Dolci、Guard、Agent、Shisa。每个模型独立打包，逐模型执行，输入是按种子生成的独立 BF16 激活。每个投影单独起进程，预热 20 次，随机交替回放 CUDA Graph 各 101 次。ZipServ 的最小行数为 8，单行时计入复制到补行缓冲区的开销。离线打包和验证不计时。

**固定 split-K 为 8**，种子 2331。下表为 QKV、O、Gate/Up、Down **四次独立计时的 P50 之和**，单位为 µs。没有在同一张图中连续执行四个投影，也没有测整层推理。全部 [32 组对照](../results/decode/zipserv/timings.csv)中 ZipServ 都慢于同轮 cuBLAS。

|活跃模型|cuBLAS 每模型 1 行|ZipServ 每模型 1 行|cuBLAS 每模型 8 行|ZipServ 每模型 8 行|
|---|---:|---:|---:|---:|
|仅基座|166.304|726.880|167.488|720.096|
|基座和 Dolci|297.216|1417.024|299.520|1404.288|
|四个变体|552.512|2796.448|559.104|2771.232|
|基座和四个变体|680.416|3488.352|688.800|3455.552|

基座的四个矩阵从 385,875,968 B 降到 274,014,240 B，即 11.3618 bpw，节省 28.99%。五个模型共 20 个矩阵在 GPU 上逐位恢复，压缩字节与全层 CPU 记录一致。另以种子 2332 对基座[扫描 split-K](../results/decode/zipserv/splits.csv) 的 1、2、4、8、16 五档。1 行和 8 行下各投影的最低 P50 都出现在 8、16、8、16 档，分别对应 QKV、O、Gate/Up、Down。逐项选最小值后合计 688.192 / 682.048 µs，同轮 cuBLAS 为 165.472 / 165.440 µs。该结果用于判断分片选择的影响，未另设独立验证集。所有输出通过 FP32 参考校验，ZipServ 最大相对 L2 误差为 0.002513。

复现时按上方链接准备 `build`、`weights` 和 `slices.json`，设置 `PYTHONPATH` 指向 `graftserve-code/kernels`。本地原始事件、元数据和复核脚本在 `gpu-runs/zipserv-h20-1229/`。另有四变体 Gate/Up 预跑两组，未计入主表。

```bash
for group in qkv o gate_up down; do
  python3 -Bu -m benchmarks.bench --methods zip --family qwen3 --layer 18 --projection "$group" \
    --warmup 20 --samples 101 --seed 2331 --zip-splits 8 \
    --cases 0:1 0:8 01:1 01:8 1234:1 1234:8 01234:1 01234:8 --out "qwen3_$group.jsonl"
  python3 -Bu -m benchmarks.bench --methods zip --family qwen3 --layer 18 --projection "$group" \
    --warmup 20 --samples 101 --seed 2332 --zip-splits 1 2 4 8 16 \
    --cases 0:1 0:8 --out "sweep_$group.jsonl"
done
```

### 7.2 ZipServ 的 H20 内核瓶颈

**结论。** 在 Qwen3-8B 第 18 层基座的 1 行和 8 行 Decode 上，分片足够时，ZipServ 主要受融合主核内三位图解码所需的整数和逻辑指令限制。小网格还会受到并行度限制。分片能补足并行度，无法消除每个权重的解码工作。

2026-12-29，在 §7.1 同一张 H20 上复用相同的上游构建、权重和种子 2332。用 Nsight Compute 2025.1 对四个投影分别跑 cuBLAS 和 ZipServ 的 1、8、16 档。每套采集有 32 个 NVTX 区间、52 次 kernel launch，全部通过逐位恢复与输出校验。[逐核计数器](../results/decode/zipserv/ncu.csv)把完整采集与每轮清缓存的对照按投影、NVTX 和 launch ID 配对。cuBLAS 的 split 留空，QKV 和 Down 的 cuBLAS 也有独立归约核。

下表取 8 行，按 [§7.1 的常规 CUDA Graph P50](../results/decode/zipserv/splits.csv) 选择分片。NCU 单次直接调用的时间只用于比较主核与归约，不能代替常规 P50。DRAM 列取清缓存对照中主核的峰值百分比，发射与 ALU 列取完整采集的主核，分母为全部经过周期。

|投影|split-K|常规 P50，ZipServ / cuBLAS (µs)|NCU ZipServ 主核 + 归约 (µs)|DRAM，ZipServ / cuBLAS|ZipServ 指令发射|ZipServ ALU|
|---|---:|---:|---:|---:|---:|---:|
|QKV|8|95.808 / 30.464|85.184 + 3.744|10.46% / 66.71%|71.03%|67.75%|
|O|16|72.000 / 20.800|60.096 + 5.312|9.70% / 63.41%|69.43%|65.79%|
|Gate/Up|8|325.920 / 69.344|313.344 + 4.224|11.66% / 81.67%|76.74%|73.27%|
|Down|16|188.320 / 44.832|174.464 + 5.248|10.49% / 73.72%|68.44%|65.48%|

**Gate/Up 的主要开销。** 8 行、split-K=8，主核占 NCU 两核时间之和的 98.67%。清缓存时 ZipServ 与 cuBLAS 主核分别读 143.07 / 201.41 MB。不清缓存时，ZipServ 的 `smsp__inst_executed.sum` 为 135,236,759 条 warp 指令，cuBLAS 为 2,360,550 条，硬件指令数相差 57.29 倍。二者分别用 HMMA 和 HGMMA，指令条数不代表等量浮点运算。按原指令数、实测约 1.803 GHz、78 SM 和每 SM 每周期 4 条 warp 指令估算，即使发射率达到 100%，主核也至少要约 240 µs，同次 cuBLAS 为 63.584 µs。该下界仅适用于这条指令路径。

- [上游解码循环](https://github.com/xxyux/ZipServ/blob/f69cea959005222bed64fc847bc3fcdcca32a904/csrc/L_Kernel.cuh#L136-L234)逐对取三张位图，做移位和掩码，用 popcount 求两路数据的前缀偏移，选择符号尾数或完整 BF16，再用 warp shuffle 更新下一组起点。[融合计算](https://github.com/xxyux/ZipServ/blob/f69cea959005222bed64fc847bc3fcdcca32a904/csrc/L_Kernel.cuh#L237-L295)把恢复出的寄存器片段交给 MMA。
- [SASS 计数](../results/decode/zipserv/ncu_sass.csv)显示，每条 HMMA 平均对应 343.92 条主核 warp 指令（含 HMMA）。仅 `LOP3 / SHF / POPC / PRMT / SHFL` 五类共 54,706,176 条，占 40.45%。此构建从第一次合并三张位图到末次分支汇合（相对 PC `0x1750–0x6150`）占动态指令的 87.62%，含穿插的加载、地址计算和 MMA，不能换算成纯解压耗时。
- 21,056 个 PC 样本中有 3,824 个未发射样本。其中 32.22% 等待固定延迟指令依赖，24.97% 遇到数学管线忙，15.40% 为 short scoreboard，8.84% 为 long scoreboard。该比例只描述未发射样本。NCU 统计的全局访问理论 sector 中约 23% 冗余，共享内存 wavefront 中约 11% 冗余。两类冗余都集中在 `LDGSTS`，值得检查异步搬运对齐。
- 1 行补到 8 行时主核同样执行 135,236,759 条 warp 指令，常规 P50 为 327.456 µs，原生 8 行为 325.920 µs。单行有效计算量偏低，但补行无法解释原生 8 行仍慢 4.70 倍。复制计入常规 P50，设备复制可能没有独立的 NCU kernel 行。

**分片的作用。** Down 的 8 行主核从 split-K=1 改为 8、16，线程块数从 64 增至 512、1,024，实测占用率从 6.25% 升至 28.50%、31.96%，主核耗时从 626.208 降至 201.312、174.464 µs。Gate/Up 在 8 档已有 3,072 个块，每线程 73 个寄存器限制每 SM 最多驻留 6 个 128 线程块，实测占用率 35.65%，接近理论 37.5%。到 16 档主核只省 1.408 µs，归约多花 1.696 µs。优先减少解码指令和串行偏移依赖，再按形状选分片。

**采集与复核。** 按 §7.1 准备环境，选定空闲的 H20，并将 `CUDA_VISIBLE_DEVICES` 设为其编号。下面的 Bash 命令对每个投影分别启动完整采集和清缓存对照。

```bash
full=(--cache-control none --set full --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed)
cold=(--cache-control all --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__issue_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum)
out=$(mktemp -d ./zipserv-ncu.XXXXXX)
for group in gate_up down qkv o; do
  for mode in full cold; do
    report="$out/$group"
    flags=("${full[@]}")
    if [[ $mode = cold ]]; then
      report="$out/cold_$group"
      flags=("${cold[@]}")
    fi
    ncu --profile-from-start off --nvtx --clock-control none "${flags[@]}" --export "$report" \
      python3 -Bu -m benchmarks.bench --methods zip --family qwen3 --layer 18 --projection "$group" \
      --cases 0:1 0:8 --zip-splits 1 8 16 --seed 2332 --counters --out "$report.jsonl" > "$report.log" 2>&1
    ncu -i "$report.ncu-rep" --page raw --csv --print-units base --print-nvtx-rename kernel > "$report.raw.csv"
    if [[ $mode = full && ( $group = gate_up || $group = down ) ]]; then
      ncu -i "$report.ncu-rep" --page source --print-source sass --csv --kernel-name BF16TripleBitmap_MM_Kernel > "$report.sass.csv"
    fi
  done
done
```

完整采集采用 kernel replay，未锁频、未强制清缓存。小矩阵在重放时可命中 L2，三个 launch 的 L2 命中率计数略超 100%，CSV 保留原读数。流量判断使用 `cold_` 列，清缓存对照不代表真实服务缓存状态。完整采集缺少 6 个 CTC 互联指标，本文未用。H20 容器原始报告在 `/root/zipserv-ncu-1229.mr60vW/`。本地原始导出与复核脚本在 `gpu-runs/zipserv-ncu-1229/`。Gate/Up 和 Down 的完整采集导出 SASS，每次 launch 的两份重复表逐项相等后只计一份，再对照原始动态指令数和 PC 样本数。

## 8. Direct12 基座与 U8S 差分

[分离布局存档](../graftserve-code/kernels/README.md#历史实验) · [容量与位宽](../results/decode/r12/widths.csv) · [活跃模型组合](../results/decode/r12/workloads.csv) · [五轮复测](../results/decode/r12/repeats.csv) · [逐项计时](../results/decode/r12/timings.csv) · [实测 DRAM 读写](../results/decode/r12/traffic.csv)

**在线 Decode 采用共享 Direct12 基座和普通 8 位 U8S。** Direct12 精确恢复基座，因此压缩基座不改变任何变体的差分。四个变体都活跃时，若基座也有请求，可以在同一组寄存器里使用已经还原的基座权重，再计算一份输出。这个场景的时间收益最大。基座没有请求时仍需读完整基座，小并发会吃亏。

### 容量与位宽

sgpu03 仅用 CPU 验证 Qwen3 全部 36 层和 Llama 全部 32 层。模型和行序沿用第 7 节。以每层 Gate/Up、Down、QKV、O 四组线性投影统计十进制 GB，不含嵌入、输出头、归一化、KV 缓存和临时张量。272 个基座投影各打包一次，1,088 个变体投影各打包九种布局，**10,064 次逐位还原零差异**。基座和普通 U8S 的 1,360 个字节数分别与上轮逐项一致。

| 每族一份基座与四个变体 | 五份 BF16 | 五份独立 Direct12 | BF16 基座 + U8S | Direct12 基座 + U8S | 基座单独压缩节省 |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 69.458 | 53.304 | 44.652 | **41.422** | 3.231 GB |
| Llama | 69.793 | 53.390 | 51.129 | **47.862** | 3.267 GB |

基座的 12 位主码省去 BF16 指数中四个固定的位。每八个值中只要有一个超出区间，或主码与异常标记冲突，就额外写 16 B 原值。计入异常后基座实际为 12.279 / 12.256 bpw。U8S 每四值打包 32 位。对同号 BF16，按基座符号定向后的 ULP 差等于原始 16 位字之差，常规区间为 [−128,127]。跨符号、越界或与保留指针冲突时，整组额外保存 8 B。两族分别有 5.36% / 16.57% 的四值组进入旁路，实际差分为 8.857 / 10.652 bpw。

下面的差分 bpw 按全部变体线性权重加权，包含主码、偏移表、对齐和异常区。时延仅测中层 Gate/Up，四变体各一行，统一 G2 S4 U2，便于隔离编码差异。G 为每个线程块的模型数，S 为输入维分片数，U 为循环展开数。

| 每值主码位数 | Qwen3 差分 bpw | Llama 差分 bpw | Qwen3 融合 µs | Llama 融合 µs |
|---|---:|---:|---:|---:|
| 4 | 11.686 | 16.480 | 329.2 | 424.0 |
| 5 | 9.797 | 15.553 | 363.3 | 455.6 |
| 6 | 8.762 | 13.468 | 373.1 | 455.1 |
| 7 | 8.533 | 11.574 | 393.1 | 477.1 |
| **8** | **8.857** | **10.652** | **233.8** | **307.3** |
| 9 | 9.513 | 10.565 | 286.2 | 356.7 |
| 10 | 10.374 | 11.105 | 291.2 | 360.9 |
| 11 | 11.341 | 11.993 | 318.4 | 393.1 |
| 8，紧凑旁路 | 8.486 | 9.390 | 389.6 | 680.4 |

普通定长中，Qwen3 用 7 位可把总量降至 40.296 GB，Llama 用 9 位可降至 47.560 GB。8 位无需拼接额外位平面或读取局部偏移，两个家族在单行和 8 行都最快。紧凑旁路把部分四值组的原值缩成 4 B 加标记内的符号和指数，总量进一步降至 40.132 / 43.459 GB，附加的查址和解码使融合投影明显变慢。

单独解压并写回四个完整 BF16 矩阵时，普通 U8S 同样最快。写回 805.3 / 939.5 MB 分别耗时 707.5 / 910.3 µs，按输出量计算为 1.14 / 1.03 TB/s。同尺寸设备内拷贝为 505.4 / 586.7 µs。融合投影不需要这份稠密中间结果。

### 真实模型的中层 Gate/Up

WeTerm 单卡 H20，TP=1。Qwen3 第 18 层为 [24576,4096]，Llama 第 16 层为 [28672,4096]。每个模型有独立 BF16 输入。每个种子预热 20 次，再以随机顺序交替回放每个候选的 CUDA Graph 各 101 次。下表是种子 2331 至 2335 各项统计量的中位数。速度比为同轮 cuBLAS 时间除以融合时间。η 为按实际码流及输入输出字节数计算的有效带宽相对值，定义见[目标](KERNEL_GOALS.md#decode-的带宽与时间目标)。

| 家族 | 在线模型 | 每模型行数 | cuBLAS µs | 共享融合 µs | 速度比 | η | 独立 Direct12 µs |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | 四变体 | 1 | 253.31 | 228.29 | 1.110× | 81.8% | 204.16 |
| Qwen3 | 四变体 | 8 | 256.99 | 229.54 | 1.119× | 82.5% | 215.39 |
| Qwen3 | 基座和四变体 | 1 | 311.90 | 238.37 | 1.309× | 77.2% | 238.72 |
| Qwen3 | 基座和四变体 | 8 | 315.94 | 238.37 | 1.324× | 78.2% | 254.72 |
| Llama | 四变体 | 1 | 298.27 | 296.67 | 1.005× | 87.2% | 241.41 |
| Llama | 四变体 | 8 | 301.73 | 298.21 | 1.012× | 87.8% | 253.18 |
| Llama | 基座和四变体 | 1 | 366.05 | 313.31 | 1.168× | 81.1% | 283.55 |
| Llama | 基座和四变体 | 8 | 370.46 | 309.95 | 1.196× | 83.1% | 301.86 |

四变体各 1、2、4、8 行和 [1,2,4,1]，五模型各 1、2、4、8 行和 [1,1,2,4,1]，两族共 20 个用例均在五轮中快于同轮 cuBLAS。Llama 四变体单行仅为 1.0008–1.0076×，应按基本持平处理。四变体不等长为 1.121× / 1.016×，五模型不等长为 1.336× / 1.207×。

每个线程块为同一输出条带解一次基座，提前发出下一组主码加载，按需读取本组旁路，在寄存器中还原 BF16，直接执行 MMA。单行直接读取原始输入。2 至 8 行把相邻两个 K=16 的输入片段打包为每 lane 一次 16 B 读取。四变体和五模型只需 256 / 320 KiB 输入工作区。每次重排、块内 FP32 归约与输出都在计时内。相对同轮原共享 Direct12 内核，四变体 8 行时两族耗时分别降低 20.3% / 19.1%。

### 适用范围

**常驻与活跃读量要分开看。** 五模型常驻相对五份独立 Direct12 节省 22.3% / 10.4%。若基座没有请求，四变体合计要读 41.422 / 47.862 GB，共享布局对比四份独立 Direct12 的 42.643 / 42.698 GB，Qwen3 少读 2.9%，Llama 多读 12.1%。独立 Direct12 在两个家族的四变体中层投影都更快。基座也有请求时，Qwen3 单行与独立 Direct12 接近，8 行更快；Llama 两项仍落后。

基座没有请求时，全部 12 个双变体组合和 8 个三变体组合都要比独立 Direct12 读更多字节。单个变体、双变体以及每模型 16、32 行的四变体在当前中层测试都慢于 cuBLAS。三变体单行为 0.902–0.926× / 0.806–0.831×，8 行为 0.981–1.008× / 0.874–0.898×。大批量 WGMMA 也未超过原生算子。若已保留热 BF16 或独立压缩副本，可按场景直接使用。额外副本和首次物化需要另计。

## 9. H20 四变体联合布局

**四变体同时 Decode 时，两族中层四种投影的 200 组配对全部达到同卡 cuBLAS 有效带宽的 95%。** 每个变体一行，Qwen3 / Llama 中层 Gate/Up 的有效带宽比为 **100.89% / 101.38%**，加速 **1.369× / 1.168×**。基座也有请求时，五模型 189/200 组过线。连续执行四种投影的 60 组图回放全部达标，最低 95.93%。[单投影计时](../results/decode/joint/timings.csv) · [连续四投影](../results/decode/joint/stack.csv) · [上一版实测 DRAM](../results/decode/joint/traffic_v7.csv) · [复现](../graftserve-code/kernels/README.md#四变体联合布局)

### 场景与实现

2026-12-23（北京时间），CodeBuddy 单卡 H20，78 SM，TP=1，驱动 535.247.01，NVCC 12.8.61，PyTorch 2.1.2+cu121，cuBLAS 120803。使用第 8 节的真实后训练基座与四个微调模型。每个模型有独立的 BF16 输入，FP32 累加，BF16 输出。K=4 时只服务四个变体，K=5 时基座也接收请求。每模型分别输入 1、2、4、8 行，另测四变体 `[1,2,4,1]` 与五模型 `[1,1,2,4,1]`。

- [联合布局](../graftserve-code/kernels/codec/layout.cu)按 16×32 块连续存放 512 B Direct12 低字节、256 B 高位和四份 512 B U8S 主码。旁路保留原值，总大小与分离布局相同。四变体共用解码后的基座片段，预读下一块时在寄存器内恢复当前权重并执行 MMA。离线转换期间需同时持有两种布局，中层 Gate/Up 五个种子的转换时间中位数为 4.99 / 5.07 ms。Llama 有一次转换为 80.31 ms，线上回放不执行转换。
- **Gate/Up** 用一个 kernel 完成投影。Qwen3 / Llama 每线程块有 20 / 23 个独立 warp，每个 warp 计算 16 个输出通道。用 `cp.async` 和 `ldmatrix` 复用原始输入。每行多留 16 B，按最大行数分派，8 行分两段。无需全局工作区。
- **QKV、O 和 Down** 沿输入维度分段，在共享内存中归约。QKV 用 4 个 warp。O 和 Down 在四变体时用 6 个 warp，在五模型时默认用 5 个。每次调用先重排激活，临时显存占用 32–1,120 KiB。
- **五模型且最多 4 行**时，O 改为单个 kernel，4 组各 5 个 warp 共用一份输入，直接生成 64 个输出通道，省去全局临时显存。Down 只保留实际需要的 1、2 或 4 行归约空间，Qwen3 对同一模型连续做两次 MMA，Llama 用 4 个 warp 并优先保留 L1 中的激活。新版 51 个特化的反汇编中，热循环均无局部内存读写。

### 整段 CUDA Graph 的有效带宽（v8）

[η 的定义](KERNEL_GOALS.md#decode-的带宽与时间目标)为 `(Q_fused / T_fused) / (Q_ref / T_ref)`。基座只计一次，四份差分包含旁路与对齐，两侧都计入 BF16 输入、输出。所有线上工作均计时，临时读写不计入有效字节。四变体单行 Gate/Up 的融合 / 稠密逻辑流量在 Qwen3 为 593.64 / 805.54 MB，在 Llama 为 815.41 / 939.79 MB。

`paired` 固定构建和分派，同一输入的融合与原生 BF16 `cuBLAS×K` 分别捕获成图，随机交替回放。种子 7101–7105 各预热 20 轮、计时 101 轮，先计算每个种子的各项指标，再对每列取中位数。下表的时间单位为 µs，等带宽耗时取 `T_ref × Q_fused / Q_ref`。

| 家族与层号 | 投影 | K×行数 | cuBLAS P50 | 等带宽耗时 | 融合 P50 | 融合 P95 | 融合 TB/s | η | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 18 | Gate/Up | 4×1 | 256.90 | 189.32 | 187.55 | 189.50 | 3.165 | 100.89% | 1.369× |
| Qwen3 18 | Gate/Up | 4×8 | 258.82 | 190.87 | 194.02 | 196.19 | 3.068 | 98.35% | 1.334× |
| Qwen3 18 | Gate/Up | 5×1 | 318.69 | 187.90 | 188.77 | 190.82 | 3.145 | 99.56% | 1.689× |
| Qwen3 18 | Gate/Up | 5×8 | 320.10 | 188.99 | 201.12 | 204.10 | 2.962 | 93.97% | 1.591× |
| Qwen3 18 | QKV | 4×1 | 91.90 | 68.23 | 58.72 | 59.97 | 2.547 | 116.51% | 1.569× |
| Qwen3 18 | O | 4×1 | 62.43 | 46.27 | 45.82 | 47.01 | 2.172 | 100.35% | 1.354× |
| Qwen3 18 | Down | 4×1 | 151.81 | 111.93 | 109.95 | 111.46 | 2.701 | 102.06% | 1.384× |
| Llama 16 | Gate/Up | 4×1 | 295.62 | 256.49 | 252.90 | 255.10 | 3.224 | 101.38% | 1.168× |
| Llama 16 | Gate/Up | 4×8 | 298.43 | 259.01 | 258.78 | 261.82 | 3.158 | 100.05% | 1.153× |
| Llama 16 | Gate/Up | 5×1 | 367.20 | 254.90 | 259.87 | 262.56 | 3.138 | 98.14% | 1.414× |
| Llama 16 | Gate/Up | 5×8 | 370.50 | 257.41 | 269.98 | 274.21 | 3.029 | 95.34% | 1.372× |
| Llama 16 | QKV | 4×1 | 92.03 | 76.60 | 66.30 | 68.10 | 2.528 | 115.50% | 1.388× |
| Llama 16 | O | 4×1 | 62.27 | 54.13 | 51.17 | 52.19 | 2.281 | 105.75% | 1.217× |
| Llama 16 | Down | 4×1 | 169.15 | 147.64 | 145.28 | 147.17 | 2.823 | 101.56% | 1.164× |

每种投影各有 2 个家族 × 5 种行数 × 5 个种子。先逐种子判定是否达到 95%，再汇总通过数。四变体最低为 96.34%。五模型最多 4 行时 160/160 组通过，每模型 8 行时 29/40 组通过。未达标的有 Qwen3 Gate/Up 和 O 各 5 组，以及 Llama Down 1 组。

| 投影 | 四变体过线 | 五模型过线 | 四变体各用例 η 中位数范围 | 五模型各用例 η 中位数范围 |
|---|---:|---:|---:|---:|
| Gate/Up | 50/50 | 45/50 | 98.35%–101.61% | 93.97%–99.56% |
| QKV | 50/50 | 50/50 | 115.23%–118.49% | 108.01%–112.32% |
| O | 50/50 | 45/50 | 97.43%–105.75% | 92.11%–107.39% |
| Down | 50/50 | 49/50 | 100.65%–102.08% | 95.08%–98.06% |

上一版 v7 的五模型通过数为 148/200，新版为 189/200。Qwen3 单行 O 从 47.81 降至 44.86 µs，4 行 O 从 48.93 降至 46.59 µs。Llama 4 行 Down 从 155.71 降至 152.74 µs。两版分别使用五个种子，各自与同时测量的 cuBLAS 比较。

**距离 95% 还有多少时间。** 用 `等带宽耗时 / 0.95` 计算允许的最长时间。五模型各 8 行时，Qwen3 中层 O 需从 48.06 降至 46.51 µs，Gate/Up 需从 201.12 降至 198.94 µs。持续回放下的 Gate/Up 差距更大，Qwen3 / Llama 还需分别缩短约 6.92 / 4.88 µs。以上按本轮 cuBLAS 时间估算，每次新测仍需重新标定。

### 实测显存带宽（v7）

下表和 [418 行硬件计数](../results/decode/joint/traffic_v7.csv) 来自 v7。新版 v8 的四变体分派保持不变，24 个四变体特化的寄存器与热循环指令统计相同。两版二进制文件不同，v8 的计数尚未取回，不能沿用 v7 的数字作为新版实测值。

`app_counters` 用 Nsight Compute 重跑整个应用，保持默认时钟策略，不主动清缓存。每组按实际 `(dram_read + dram_write) / Σ kernel_duration` 计算，计入所有输入重排与 split-K 归约。种子 6101 覆盖四类投影，6102 和 6103 追加复测 Gate/Up。**共 120/120 组达到 cuBLAS 实测 DRAM 带宽的 95%。** 四变体 60/60 组，最低 99.66%。五模型 60/60 组，最低 95.30%。 最接近阈值的 Qwen3 五模型 8 行 Gate/Up 分别为 95.30%、96.88%、96.24%。下表列出种子 6101 的 Gate/Up 实测结果，斜杠两侧依次是融合和稠密。

| 家族与层号 | K×行数 | 实读 MB | 实写 MB | DRAM TB/s | 相对 DRAM 带宽 |
|---|---:|---:|---:|---:|---:|
| Qwen3 18 | 4×1 | 594.58 / 805.39 | 0.18 / 3.71 | 3.260 / 3.164 | 103.01% |
| Qwen3 18 | 4×8 | 594.80 / 805.61 | 0.46 / 3.55 | 3.173 / 3.173 | 99.99% |
| Qwen3 18 | 5×1 | 594.59 / 1006.70 | 0.18 / 1.32 | 3.249 / 3.166 | 102.61% |
| Qwen3 18 | 5×8 | 594.87 / 1006.99 | 0.73 / 4.51 | 3.039 / 3.189 | 95.30% |
| Llama 16 | 4×1 | 816.84 / 939.61 | 0.20 / 4.19 | 3.339 / 3.232 | 103.30% |
| Llama 16 | 4×8 | 817.08 / 939.82 | 0.70 / 3.93 | 3.219 / 3.230 | 99.66% |
| Llama 16 | 5×1 | 816.80 / 1174.48 | 0.45 / 1.37 | 3.226 / 3.261 | 98.93% |
| Llama 16 | 5×8 | 817.16 / 1174.79 | 0.54 / 5.32 | 3.143 / 3.222 | 97.57% |

四变体单行时，Gate/Up 的 cuBLAS 实测达到约 79%–80% 的持续峰值，SM 吞吐约 7%，适合作为带宽基准。QKV、O 的 cuBLAS 仅约 2.24–2.30 TB/s，QKV 和 Down 还包含每模型一次独立归约。短投影的相对值高于 100% 只表示超过对应形状的 cuBLAS。Nsight 分别测量 kernel，CUDA 事件覆盖整次图回放，两者不能混用。例如 v7 的 Qwen3 五模型 O 在 8 行时硬件比值为 100.19%，该版整段 η 为 91.39%。

逐 kernel 重放可能使小矩阵命中 L2，造成实际 DRAM 读量偏低。逐次清缓存的 `cold_counters` 测了 1 行和 8 行，四变体 16/16、五模型 15/16 达到 95%。唯一例外为 Qwen3 五模型 8 行 O 投影，耗时 44.80 µs，其中输入重排 2.72 µs，实测带宽为 cuBLAS 的 91.40%。表中 `counters` 和 `rotate_counters` 是逐 kernel 重放、保持缓存的额外诊断，分别加入更多方法或轮换层。

### 四项投影连续回放（v8）

在一张 CUDA Graph 中依次运行 QKV、O、Gate/Up 和 Down，各自使用对应层的真实权重和独立输入。每个种子预热 30 轮，计时 301 轮。种子 7501–7503 的 **60/60 组 η ≥ 95%**，最低为 Llama 五模型 8 行的 95.93%。[逐种子数据](../results/decode/joint/stack.csv)保留整张图的 P50 和 P95。表中时间是三个种子 P50 的中位数，单位 µs。投影之间没有注意力或激活函数等计算，也没有将前一项输出传入下一项。复测脚本与原始数据见本地归档内的 `results/diagnostics/stacked7.py` 和 `results/raw/stack_*`。

| 家族与层号 | K×行数 | cuBLAS | 融合 | η | 加速比 |
|---|---:|---:|---:|---:|---:|
| Qwen3 18 | 4×1 | 534.24 | 383.26 | 102.86% | 1.394× |
| Qwen3 18 | 4×8 | 543.20 | 397.12 | 101.05% | 1.368× |
| Qwen3 18 | 5×1 | 667.58 | 388.77 | 101.43% | 1.718× |
| Qwen3 18 | 5×8 | 674.94 | 414.37 | 96.36% | 1.629× |
| Llama 16 | 4×1 | 594.98 | 498.59 | 103.23% | 1.193× |
| Llama 16 | 4×8 | 603.46 | 515.65 | 101.15% | 1.169× |
| Llama 16 | 5×1 | 740.03 | 510.82 | 100.25% | 1.448× |
| Llama 16 | 5×8 | 750.75 | 536.06 | 97.00% | 1.400× |

### 稳定性与适用边界（v8）

- **三层轮换。** `rotate` 用 7201–7203 轮换 Qwen3 第 18、0、35 层和 Llama 第 16、0、31 层。四类投影的四变体 360/360 组过线，最低 η 为 96.45%。五模型共 305/360 组过线，按 Gate/Up、QKV、O、Down 分别为 75、90、76、64 组，各测 90 组。所有用例的加速比中位数均大于 1。Qwen3 第 35 层单行四变体 Gate/Up 的 η 为 106.62%，旁路使逻辑读写增至 780.17 MB，实际加速约 1.10×。
- **Gate/Up 持续负载。** `steady` 用 7401–7403 预热 150 轮、回放 2,401 轮。四变体 12/12 过线，8 行 η 为 96.95% / 99.17%。五模型单行 6/6 过线，8 行 0/6 过线，η 为 91.82% / 93.37%。
- **尾延迟。** 主指标用 P50。若用两条路径各自的 P95 耗时代入相同公式，四变体中层配对仍为 200/200，最低 95.45%，轮换为 360/360，持续负载为 7/12。连续四投影中四变体为 30/30、五模型为 26/30。这是对两侧耗时分位数的比较，不能解释为单轮达到目标的频率。
- **同轮对照。** `controls` 用 7301–7303，四变体单行旧共享路径为 222.91 / 302.66 µs，联合布局为 193.54 / 256.22 µs，耗时降低 13.2% / 15.3%。独立 Direct12 为 200.35 / 240.19 µs，Llama 上仍有优势。五模型单行联合布局为 194.40 / 265.60 µs，独立 Direct12 为 245.15 / 294.50 µs。额外对照中四变体 30/30、五模型 16/30 过线。`rotate_controls` 用 7451 同时轮换层和对照，四变体 12/12、五模型 7/12 过线。
- **正确性。** 210 个源切片经 SHA-256 校验。两族各三层共 120 个投影矩阵、6,165,626,880 个 BF16 权重逐位一致，输出与相同累加顺序的稠密 MMA 逐位一致。计时表中联合路径对 FP32 参考的最大相对 L2 为 0.001771，最大绝对误差为 0.062408。合成输入、边界行数及可变输入 CUDA Graph 等 1,270 项检查和原有的 984 项设备回归通过。memcheck 和 synccheck 均为零错误。系统旧版 racecheck 在退出时异常，换用 CUDA 12.8 配套的 Compute Sanitizer 2025.1 后，原生 27 次混合行数启动及另 74 项 Python 路径检查均为 0 错误、0 警告。
- **环境。** PyTorch 自带的 cuBLAS 在本机运行 BF16 时触发 SIGFPE，统一在独立进程中加载私有 cuBLAS 12.8.3.14。预加载时 memcheck 曾在 cuBLASLt 初始化报告 `cuCtxGetLimit` 参数错误。重跑检查时去掉预加载，仅将 FP32 参考移至 CPU，联合投影和同序稠密 MMA 仍在 H20 执行。

该布局面向四个固定变体同时活跃和可选的基座请求。小 K 或活跃集合经常变化时保留分离布局和独立 Direct12。以上只验证单卡线性投影，未计入激活、注意力、KV 缓存和服务调度。

两份归档保存在本地 `gpu-runs/`。各自在独立目录解压后使用 `bash verify.sh` 核验文件并重建表格。归档包含源码、原始记录与验证日志，未包含模型权重或二进制库。

| 归档 | 可重建结果 | SHA-256 |
|---|---|---|
| `graftserve-h20-joint-v8-events-20261223.tar.gz` | 854 行计时、60 组连续投影 | `363143b1a876908685f339f9ae702281e6e2f879f96e16e2bd5028ef29aa4c2d` |
| `graftserve-h20-joint-v7-20261223.tar.gz` | 上一版计时、418 行硬件计数与连续投影 | `964c728270d69dee6f46cd8bb7f6a667f363eb5e24d7863ee25ed3a57c60aa15` |

## 10. H20 基座与任意变体子集

**单投影直接调用 `cmd()`，两族中层五轮 3,600/3,600 快于同模式 cuBLAS，加速中位数 1.538×，3,018/3,600 达到 95% 有效带宽。** [同轮配对](../results/decode/subset/launch5.csv)中，直接调用比每个投影单独回放一张图的 P50 缩短 5.216 µs（中位数），两种模式使用同一份融合代码和缓冲区。结果只覆盖投影微基准。

基座和任意 1–4 个变体各自有请求时，原先的单图主表中 3,600 组投影全部快于同轮 cuBLAS，实际加速中位数为 1.446×。 按每组的逻辑字节和 P50 计算，有 1,988 组达到同卡 cuBLAS 有效带宽的 95%。QKV 达标 897/900，O 仅 228/900。独立的三层轮换有 46 组慢于 cuBLAS，全部集中在 Qwen3 第 35 层基座和 Dolci 双路。

[实现与复现](../graftserve-code/kernels/README.md#基座和任意变体子集) · [逐用例与对照](../results/decode/subset/timings.csv) · [逐种子](../results/decode/subset/cases.csv) · [各组通过数](../results/decode/subset/seeds.csv) · [独立 DRAM 测量](../results/decode/subset/traffic.csv) · [任务与指纹](../results/decode/subset/jobs.csv)

### 请求和权重

2026-12-23，WeTERM 容器内单张 H20，78 SM，驱动 535.247.01，CUDA 12.8.61，PyTorch 2.6.0a0+ecf3bae40a.nv25.01，cuBLAS 120803。只使用 GPU 7，保留原有进程和时钟设置。模型、槽位和矩阵来自第 8 节的真实切片，输入为按种子生成的独立 BF16 张量。基座占槽位 0，K 含基座，K=2、3、4、5 时每族分别有 4、6、4、1 种组合。每种组合测每模型 1、2、4、8 行，再测基座 8 行、变体各 1 行和反向混合。每次打包后 90 个请求用例共用同一个常驻联合缓冲区。

[选择性投影](../graftserve-code/kernels/decode/selective.cu)复用第 9 节的 2,816 字节权重块。每个 warp 恢复 16×32 片段，基座片段只解一次，既计算基座输出也用于恢复变体。每次只读指定槽位的主码和旁路值。按 K、形状和行数选择分块。双路单行 Gate/Up 用 8 个 warp 沿 D 切分，直接读 X。较高的 Gate/Up 输入用共享内存暂存 X。较窄的投影用块内归约，较长的 Down 点积可顺次消费不同模型的 X，降低活跃寄存器数。五模型基座 5–8 行、变体各 1 行的 Gate/Up 和 O 使用较小的输入块，其余五模型请求直接复用 v8。分派表与实际使用的工作区见计时表。

[计分方法](KERNEL_GOALS.md#decode-的带宽与时间目标)保持不变。BF16 基线计 K 份矩阵，融合逻辑字节计一份基座和入选的差分，双方均计所有活跃模型的输入输出。η 是两者的有效带宽比。实际加速比为同轮 cuBLAS P50 除以融合 P50。每组分别计入重排、解码、乘加、归约、写回和对应的启动开销。两项指标分开报告，保留全部未达标用例。各项中位数独立计算。

### 中层五种子单图回放

Qwen3 第 18 层与 Llama 第 16 层，种子 8501–8505，每个方法预热 20 次后交替回放 101 次。以下按模型组合、行数、族、投影和种子等权。最后一列要求同一用例的五个种子全部过线。

| K | η ≥ 95% | η 中位数 | 最低加速 | 加速中位数 | 五轮均达标 |
|---|---:|---:|---:|---:|---:|
| 2 | 467/960 | 94.83% | 1.185× | 1.379× | 83/192 |
| 3 | 840/1,440 | 95.78% | 1.273× | 1.484× | 155/288 |
| 4 | 515/960 | 95.55% | 1.278× | 1.508× | 96/192 |
| 5 | 166/240 | 95.81% | 1.343× | 1.591× | 32/48 |
| 合计 | **1,988/3,600** | **95.50%** | **1.185×** | **1.446×** | **366/720** |

按种子顺序分别有 397、401、401、393、396 组达标，每轮分母为 720。按投影看，QKV、O、Gate/Up、Down 的通过数分别为 897、228、387、476，每类分母为 900。未过线的 1,612 组还需缩短的时间中位数为 1.98 µs。其中双路 O 有 240 组，加速中位数 1.267×，全部未过线，差距中位数为 2.31 µs。QKV 和 Down 的 cuBLAS 均计入额外归约。η 高于 100% 只表示超过同一形状的基线。

双路单行 Gate/Up 的 P50、P95 和 95% 耗时上限单位为 µs。

| 家族 | 槽位 | cuBLAS P50 | 融合 P50 | 融合 P95 | 上限 | η | 加速 | 过线 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 01 | 130.336 | 90.720 | 91.648 | 89.877 | 94.07% | 1.436× | 0/5 |
| Qwen3 | 02 | 131.040 | 89.760 | 90.784 | 88.615 | 93.76% | 1.459× | 0/5 |
| Qwen3 | 03 | 130.688 | 89.664 | 90.592 | 88.197 | 93.38% | 1.456× | 0/5 |
| Qwen3 | 04 | 130.272 | 93.024 | 93.824 | 92.167 | 94.12% | 1.400× | 0/5 |
| Llama | 01 | 153.056 | 115.552 | 116.736 | 117.179 | 96.34% | 1.325× | 4/5 |
| Llama | 02 | 152.480 | 116.256 | 117.696 | 117.848 | 96.30% | 1.312× | 5/5 |
| Llama | 03 | 151.744 | 116.864 | 117.984 | 118.779 | 96.56% | 1.298× | 5/5 |
| Llama | 04 | 151.872 | 107.424 | 108.800 | 108.398 | 95.78% | 1.413× | 4/5 |

### 同轮对照

种子 8501 单独交替测量所有方法。表内为双路单行 `01:1` 的中层 Gate/Up P50，单位 µs。分离布局用 G=K、S=4、展开 2 并预取，与联合缓冲区读取相同的逻辑字节。

| 配对 | cuBLAS×2 | 独立 Direct12×2 | 分离布局 | 选择性投影 | 相比分离布局缩时 |
|---|---:|---:|---:|---:|---:|
| Qwen3 与 Dolci | 130.016 | 101.920 | 121.056 | 90.112 | 25.56% |
| Llama Instruct 与 Guard | 151.424 | 120.544 | 136.896 | 114.208 | 16.57% |

- 对所有 K 和投影，选择性投影 720/720 快于分离布局，加速中位数 1.347×。711/720 快于独立 Direct12，中位数 1.137×。9 个例外均为 Llama 中层 K=4 的 QKV。以五模型 Gate/Up 为例，联合权重常驻 Qwen3 593.41 MB、Llama 815.15 MB，五份独立 Direct12 分别为 762.78 MB、897.38 MB。双路 `01:1` 只计 263.85 / 341.76 MB 逻辑读写。
- 五模型 48 个对照里有 44 个直接调用 v8，只将剩下四个基座 8 行、其余各 1 行的用例作为不同内核比较。Qwen3 / Llama 的 Gate/Up 从 210.400 / 279.168 µs 降到 202.112 / 270.528 µs，O 从 47.744 / 53.312 µs 降到 45.792 / 50.880 µs。O 的输入临时缓冲区由 320 KiB 降到零。

### 跨层和持续回放

| 测试 | 每种子样本 | η ≥ 95% | 快于 cuBLAS | η 中位数 | 最低加速 | 加速中位数 |
|---|---:|---:|---:|---:|---:|---:|
| 三层轮换，五种子 | 101 | 5,314/10,800 | 10,754/10,800 | 94.91% | 0.904× | 1.410× |
| 中层四投影连续图，三种子 | 301 | 328/540 | 540/540 | 95.65% | 1.274× | 1.435× |
| 中层 Gate/Up 长回放，三种子 | 1,001 | 149/540 | 540/540 | 93.56% | 1.277× | 1.389× |

三层轮换用 Qwen3 的 18、0、35 层和 Llama 的 16、0、31 层，种子 8601–8605。K=2、3、4、5 分别有 1,144/2,880、2,291/4,320、1,459/2,880、420/720 达标。两个家族 2,160 个不同用例中，1,001 个五轮均过线。

**特殊层单列。** 慢于 cuBLAS 的 46 组全部是 Qwen3 第 35 层的 `01`，其中 Gate/Up 30 组、O 16 组。Dolci 在这两块矩阵中分别有 99.858% 和 99.857% 的四权重组走 BF16 旁路。两路所需权重比两份 BF16 多约 12.8%。这 46 组全部通过 η 检查，实际延迟仍然更高。汇总保留这些结果，未为该层额外存储或运行特殊格式。

四投影连续图在种子 8701–8703 下按 QKV、O、Gate/Up、Down 的顺序回放，四组输入独立。K=2、3、4、5 分别通过 77/144、150/216、74/144、27/36。未包含注意力、激活、残差、KV 缓存或服务调度，不能换算成 vLLM 吞吐。Gate/Up 长回放用种子 8801–8803。两类实验均先预热 30 次。长回放的 149 个通过用例中，Qwen3 占 4 个，Llama 占 145 个。

按同一组 1,001 次回放中的首尾各 101 次（存档 `kernels/diagnostics/replay_drift.py`）分别计算，Gate/Up 的 η 中位数从 94.33% 降至 93.08%，达标数从 217/540 降至 145/540。配对的 cuBLAS P50 增幅中位数为 1.05%，融合为 2.41%。Qwen3 的融合 P50 增幅中位数为 2.94%，Llama 为 2.27%。主表保留每组全部 1,001 次。

### 单投影直接提交

**在这张 H20 上单独执行投影时，推荐复用已准备的命令并直接调用 `cmd()`。** 逐投影各自启动 CUDA Graph 会增加固定耗时。已合并成更大图的服务需要测量完整图再决定。

[启动方式对照](../graftserve-code/kernels/benchmarks/launch_modes.py)让两种模式使用相同的权重、输入、输出地址、工作区、CUDA 流和编译产物。两种模式的输入相同，输出逐位核对。每轮随机安排两种模式的顺序，压缩投影与 cuBLAS 严格交替执行。两边均先创建事件池，预热 20 次，逐投影测 101 次。每种模式分别与同模式的 cuBLAS 比较。该对照与上面的单图主表使用不同的交替顺序，独立汇总。

- [三轮对照](../results/decode/subset/launch.csv)用种子 9601–9603。直接提交的 P50 在 2,160/2,160 组更低，缩时中位数为 5.184 µs，加速中位数为 1.534×。达到 95% 有效带宽的组数从 1,141 增至 1,808。
- [五轮确认](../results/decode/subset/launch5.csv)用与主表相同的种子 8501–8505。直接提交的 P50 在 3,600/3,600 组更低，P95 在 3,600/3,600 组更低。与直接提交的 cuBLAS 相比，3,600/3,600 组更快，最低加速 1.248×。η 中位数为 100.27%。720 个不同用例中有 584 个五轮均达标。

| 投影 | 融合 P50 缩短中位数 | 缩短比例中位数 | 单图加速 | 直接加速 | 单图 η ≥ 95% | 直接 η ≥ 95% |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 4.544 µs | 9.96% | 1.542× | 1.724× | 896/900 | 900/900 |
| O | 5.312 µs | 15.60% | 1.369× | 1.499× | 225/900 | 675/900 |
| Gate/Up | 5.760 µs | 3.75% | 1.394× | 1.428× | 311/900 | 544/900 |
| Down | 4.816 µs | 5.42% | 1.431× | 1.521× | 447/900 | 899/900 |
| 合计 | 5.216 µs | 7.60% | 1.441× | 1.538× | 1,879/3,600 | 3,018/3,600 |

五轮直接提交按 K=2、3、4、5 分别有 674/960、1,344/1,440、776/960、224/240 组达标。缩时取每组的单图 P50 减去同组直接提交的 P50 后求中位数。两种加速比均报告各自的中位数。这里的结果只适用于预先准备的单投影调用，未计入请求调度和首次准备成本。

单行 `01:1` 的 Gate/Up 直接提交时，Qwen3 的中位 P50 为 87.776 µs、η 为 95.02%，仅 3/5 达标。Llama 分别为 111.200 µs、97.09%，5/5 达标。双路 O 只有 57/240 达标。全部投影未达标的 582 组中，将每组 P50 降到本组上限还需缩短的时间中位数为 1.41 µs。

### 图启动诊断

[跨三层的事件记录](../results/decode/subset/span.csv)固定权重、输入、地址和顺序，只改变事件边界与 CUDA Graph 数量。每类投影各 42 组，含两族、7 种请求和种子 8901–8903。每个样本覆盖中、首、末三层的同类投影，各方法各 101 个样本。

| O 投影的时间区间 | 三层合计 η 中位数 | η ≥ 95% | Qwen3 `02:8` 三层合计 P50 |
|---|---:|---:|---:|
| 三张图各计时一次后相加 | 90.49% | 6/42 | 79.008 µs |
| 同样三张图共用一对事件 | 91.50% | 9/42 | 75.616 µs |
| 三次投影合进一张图 | 93.80% | 20/42 | 62.464 µs |

图启动会影响短投影的有效带宽。即使合成一张图，Qwen3 `02:8` 的三层 O 也仅达到 88.37%。单投影结果保留启动开销，未扣除估计的固定时间。

### 实测 DRAM 读写

Nsight Compute 在种子 8501 上独立测量。不清缓存的应用重放共 1,440 条命令、4,400 次内核启动。每条命令内累加所有内核的实测 DRAM 读写量，除以这些内核的累计耗时，再与同组 cuBLAS 比较。表中带宽和比例分别取中位数。末列按相同种子和请求查独立的单投影 CUDA 事件，含启动开销。两套数据分开计分。

| 投影 | cuBLAS TB/s | 融合 TB/s | DRAM 带宽比 | 硬件比值 ≥ 95% | 事件 η ≥ 95% |
|---|---:|---:|---:|---:|---:|
| QKV | 2.312 | 2.559 | 110.62% | 180/180 | 179/180 |
| O | 2.519 | 2.541 | 101.14% | 153/180 | 46/180 |
| Gate/Up | 3.275 | 3.147 | 96.11% | 130/180 | 79/180 |
| Down | 2.785 | 2.768 | 99.02% | 171/180 | 93/180 |
| 合计 | 2.639 | 2.710 | 99.87% | 634/720 | 397/720 |

选择性投影实际 DRAM 读取量为「基座、入选差分和 X」字节数的 99.82%–100.52%，中位数 99.99%。这与只读入选码流的预期相符。读量的分母去掉了输出，事件 η 的分子仍含输出。cuBLAS 各命令按内核时长加权的 DRAM 和 SM 吞吐占峰值的中位数分别为 65.70% 和 15.20%。

清缓存对照只取每模型 1 行和 8 行，加入独立 Direct12、分离布局和五模型 v8，共 976 条命令和 2,188 次内核启动。选择性投影 201/240 的实测 DRAM 带宽比达到 95%，中位数为 100.16%。每次内核重放前清缓存也会影响输入重排和归约的中间数据，不能把计数器时长当作日常回放时延。

### 验证与归档

- 210 个输入切片 SHA-256 匹配。首、中、末层 120 个真实矩阵逐位核验，基座与各入选变体均独立输出。对照同分段顺序的稠密 MMA 逐位检查 BF16 结果，再核对 FP32 参考值及图回放。单投影最大输入临时缓冲区为 1,120 KiB，四投影同时持有缓冲区时最多 1,760 KiB。两项都是算子的显式全局工作区。所有计时任务中选择性路径相对 FP32 的最大相对 L2 误差为 0.001787，最大绝对误差为 0.104382。
- 106 项 CPU 单元测试通过。选择性路径 458 张图、3,549 项逐位检查，覆盖槽位排列、非整块输出、不同输入高度、未入选码流改写和图回放输入更新。原有联合布局、带宽、GPU 和位宽回归分别通过 1,270、984、1,118、742 项。CUDA 12.8 构建的 84 个选择性库实例中有 81 个投影、3 个输入重排，无寄存器溢出。
- Compute Sanitizer 2025.1 的 memcheck、synccheck、racecheck 各运行 111 张图、725 项检查，没有按内核名过滤。前两项均为零错误，racecheck 为零冲突、零错误、零警告。
- [八张表及字段含义](../results/decode/subset/README.md)包含同轮两种启动方式、每个种子和每项硬件计数。原始事件、Nsight CSV、命令与源码保存在本地 `gpu-runs/graftserve-h20-subset-20261223.tar.gz`。解压后运行 `bash verify.sh`。已在空目录核验 219 个文件指纹，重算的八张表与发布版本逐字节一致。

## 11. H20 联合布局仅基座

仅有基座请求时，调用 [`bank.prepare_decode([x0], ids=[0])`](../graftserve-code/kernels/README.md#基座和任意变体子集)。[K=1 特化](../graftserve-code/kernels/decode/selective.cu)沿用联合布局和基座异常值索引。每个 16×32 权重块的步长为 2,816 B，仅加载前 768 B 的 Direct12 主码，按需读取基座原值。每个线程块将输入暂存到共享内存，直接在寄存器中还原权重并计算。四个变体仍在显存中，无需新增基座副本、重排输入或写回解压权重。

**单投影直接提交。** Qwen3 第 18 层和 Llama 第 16 层，单张 H20，真实权重、独立 BF16 输入，每模型 1、2、4、8 行，种子 8531–8535。每组预热 20 轮，测量 101 次。加速比为同模式 cuBLAS P50 除以融合 P50，η 为加速比除以按逻辑读写量计算的理想值。表中两项条件为 η ≥ 80% 且加速比严格大于 1.2×。K=1 与第 10 节的 K=2–5 分开统计。

| 投影 | 加速中位数 | η 中位数 | 快于 cuBLAS | 同时达标 |
|---|---:|---:|---:|---:|
| QKV | 1.249× | 95.33% | 40/40 | 40/40 |
| O | 0.888× | 68.20% | 5/40 | 0/40 |
| Gate/Up | 1.259× | 95.91% | 40/40 | 40/40 |
| Down | 1.310× | 99.98% | 40/40 | 35/40 |
| 合计 | 1.244× | 94.76% | 125/160 | 115/160 |

O 是唯一出现慢于 cuBLAS 的投影。Down 未过线的 5 组均为 Llama 8 行。另测每个投影单独回放 CUDA Graph，加速中位数 1.198×，76/160 同时达标。以上均使用预先准备的命令，未计入调度和首次打包。[五轮原始计时汇总](../results/decode/base_only/launch.csv)

**验证。** 在相同构建下，用 Nsight Compute 清缓存单独采集两族 1 行和 8 行共 16 个配置。每个基座投影只发射一个 kernel，全局工作区 0 B，实测 DRAM 读取量为基座加输入预算的 100.006%–100.044%。[硬件读写](../results/decode/base_only/traffic.csv)

107 项 CPU 单测、1,118 项 GPU 基础检查通过。选择性投影共 498 张图、3,629 项逐位检查。新增 K=1 验证改写全部未选差分主码并清零差分旁路，对照同序稠密 MMA 和 FP32 参考，覆盖 1–8 行及非整块尾部。20 个 K=1 编译实例均无寄存器溢出。Compute Sanitizer 的 memcheck、synccheck 和针对 K=1 的 racecheck 未发现错误。[原始数据与离线核验](../results/decode/base_only/README.md)

## 12. Qwen3-8B 十份全参微调的差分分布

2026-12-25 在 sgpu03 上进行 CPU 调查。以 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 为统一参考，保留所有抽到的重尾模型。三个并行任务分别研究有序 ULP、原始位模减和 XOR。以下只判断无损容量和块内数据量，未测 GPU 时间。

### 12.1 样本与计费口径

Hugging Face 的 `base_model:finetune:Qwen/Qwen3-8B` 返回 2,544 个不同仓库。要求单一直接参考、可公开下载、完整 BF16 和全参微调标记，排除已测的 Guard、Agent、Dolci、Shisa 及标注的适配器、合并或量化产物。剩余 [781 个仓库](../results/q8_survey/frame.csv)，来自 53 个账号。用种子 `20261225` 先对账号做哈希随机排序，再对账号内仓库做哈希随机排序。取前十个账号各自的第一份，避免大批量上传者占据大部分样本。这个样本反映所选发布者，不按下载量加权，也不代表全体 Qwen。

十份模型均标注了 `llama-factory` 和 `full`。[LLaMA-Factory 生成模型卡的代码](https://github.com/hiyouga/LLaMA-Factory/blob/main/src/llamafactory/train/trainer_utils.py#L79-L90)将微调类型写入标签。按 [固定版本](../results/q8_survey/models.json)核对配置、模型卡、训练状态、分片 SHA-256 和全部 399 个 BF16 张量。训练步数来自各仓库的 `trainer_state.json`，可能只包含最后一个阶段。S01 说明先继续预训练再微调，S09 说明做了两阶段 SFT。全参训练方式仍依赖发布者声明。

每份模型有 8,190,735,360 个权重。计费覆盖第 0–35 层全部 QKV、O、Gate/Up 和 Down。每份 144 个组合矩阵、6,945,767,424 个权重，共计 **1,440 个组合矩阵和 69,457,674,240 个权重**。差分 bpw 取 8 × 总字节 / 总权重，共享参考、嵌入、LM head 和归一化不计入分母或分子。

[张量校验](../results/q8_survey/checks.csv)显示十份线性层指纹均不同，2,520 个原始线性张量各有至少一个值发生变化。另对全部线性权重按真实浮点值计算均方根距离，十份模型都更接近声明的 Qwen3-8B，详见与 [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) 的[对照](../results/q8_survey/diagnostics.csv)。

### 12.2 差分与离群值

距离取 BF16 单调序号的绝对差，统计时不做模回绕。变号按符号位不同计。表中块内 P99 统计一个 16×16 块内有多少个值超过 127 ULP，计入空块。XOR 置位数统计两个 BF16 位模式有多少位不同。

|模型与模型卡|训练步数|不变 %|变号 %|ULP P50|P99|P99.9|>127 ULP %|块内 >127 的 P99|XOR 置位均值|XOR 置位 P99|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[S01 · FormalMath](https://huggingface.co/etiennebamas/formalmathatepfl/blob/4baa3e6e3595aafb98651983916c1ce9e56a4cb6/README.md)|21573|0.70|8.984|49|30595|30766|25.13|143|4.49|9|
|[S02 · TradingAgentRL](https://huggingface.co/chifural/TradingAgentRL-Qwen3-8B-SFT/blob/77c2c2624cda7968e8da3a69564e11d0ec855b12/README.md)|819|24.33|0.270|1|103|29050|0.81|10|1.92|8|
|[S03 · Debug unlearn](https://huggingface.co/jackysnake/qwen-debug-unlearn/blob/ddb8cccd327409a4599d99af2e8953e5020ef70e/README.md)|4218|10.27|0.666|3|296|29563|2.00|21|2.59|8|
|[S04 · MCP SFT](https://huggingface.co/yueqis/full_sft_v0_4_mcp-qwen3-8b/blob/3be0d2251333ce6b84a78b2db6bd82d577087048/README.md)|1122|21.61|0.303|1|116|29139|0.91|10|2.02|8|
|[S05 · Mixed agent](https://huggingface.co/lemonhat/Qwen3-8B-mixed_agenttuning_2and3_apps_C2re/blob/7ef8904fb832d8fcba5bfc9a68ae9f410382c9c6/README.md)|3824|22.58|0.280|1|107|29111|0.84|8|1.98|8|
|[S06 · Movie SFT](https://huggingface.co/zhanxing/afm-crag-movie-sft-v2/blob/a97e27e507453c3a7559ec807898f500a0f21441/README.md)|506|36.35|0.177|1|67|28709|0.53|9|1.54|7|
|[S07 · SERA-3160](https://huggingface.co/laion/sera-3160__Qwen3-8B/blob/51046d840c7d01b443f7b46daa13e87545dd7fef/README.md)|231|72.27|0.049|0|18|199|0.15|3|0.64|6|
|[S08 · StackExchange](https://huggingface.co/DCAgent2/gemini25flash-stackexchange-overflow-32ep-512k-v3-traces/blob/12ac925f06a4b3d93a54ee79670f1e17bb3f1372/README.md)|1113|60.50|0.080|0|30|404|0.24|3|0.93|7|
|[S09 · Shiyelnts](https://huggingface.co/revy1/shiyelnts-ori-3/blob/fba750aac83279329f870f63542cf16fb9d4d06c/README.md)|1270|7.62|0.840|4|451|29760|2.53|15|2.81|9|
|[S10 · Bash traces](https://huggingface.co/Jashan887/64_Bash_GPT5_Traces/blob/ba0819681326c65d1d6ec4fead88881f79667d27/README.md)|2394|56.78|0.095|0|35|686|0.29|4|1.02|7|

- **长尾来自两类不同现象。** 合并十份后，31.30% 的值逐位不变，绝对 ULP 的 P50 / P90 / P99 / P99.9 为 1 / 29 / 29,227 / 30,595。权重变号率为 1.174%，变号占超过 1,023 ULP 的 99.20%，但只占超过 127 ULP 的 35.12%。只把变号作为例外会漏掉很多同号的大差分。接近零的权重跨过零点时可以跨越大量 BF16 序号，不能据此推断实际浮点改变量很大。
- **参考权重的指数能预测大部分常见长尾。** 仅 5.05% 的参考值绝对值小于 2⁻¹⁰。这部分在 S02–S10 中覆盖 89.75% 的大于 127 ULP 差分，在 S01 中仅覆盖 18.48%。S01 的中位距离本身就达到 49 ULP。十份一起算，T2 的逐投影经验熵加权平均为 4.346 bit，按基座指数分 16 档后为 3.761 bit。两者未计编码开销。
- **异或会放大进位。** 十份中所有距离恰为 1 ULP 的权重，仍有 6.19% 的 XOR 值达到 16 以上。S02–S10 的 XOR ≥256 的位置中，67.98% 的有序距离仍在 127 以内。按 XOR 的数值大小直接分级，会让这些邻近权重占用额外档位。

[逐指数计数](../results/q8_survey/exponents.csv) · [联合计数](../results/q8_survey/joint.csv) · [实际浮点距离](../results/q8_survey/reference.csv) · [ULP 块统计](../results/q8_survey/ulp_tiles.csv) · [XOR 各位翻转与置位数](../results/q8_survey/xor_hist.csv)

### 12.3 无损编码的对照

**建议优先验证基座指数条件下的固定主码与可变后缀。** 每个组合矩阵选择 1–6 位主码，基座 BF16 的指数字段截到 110–125，选择 16 张小表之一。主码指定残差区间和后缀长度。超出区间的单值用 16 位完整符号。每 512 个权重有独立后缀起点。把有序模减加 ZigZag、原始 16 位模减加 ZigZag 和直接 XOR 放入这套完全相同的格式，计入主码、后缀、表、索引、对齐和读保护，全部逐位回读。表格最后三种差分均指这套格式。

Fixed 路径按整个矩阵依次尝试 Fixed8、Wide9 和 U8S。C4 指 T2+C4，和 XOR+C4 按相同 16×16 块计费。C4 的这两列按格式核算字节，T2 另有独立实包校验，XOR+C4 未做完整码流回读。除百分比和最后一列外，单位为 bpw。

|模型|Fixed 路径|回退权重 %|C4|XOR+C4|分级主码|有序差|模差|XOR|有序差块 P99 / B|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|S01|18.751|100.000|12.541|14.147|10.266|9.626|9.626|10.782|764|
|S02|6.410|6.522|5.220|6.126|4.922|4.164|4.163|5.046|380|
|S03|8.759|59.179|6.515|7.329|6.003|5.239|5.238|6.136|452|
|S04|6.432|9.420|5.438|6.361|5.068|4.302|4.302|5.204|380|
|S05|6.411|9.783|5.354|6.262|4.995|4.243|4.243|5.137|360|
|S06|6.324|6.522|4.585|5.339|4.324|3.638|3.637|4.541|356|
|S07|6.094|0.000|2.688|3.199|3.279|2.712|2.712|3.165|248|
|S08|6.069|0.000|3.390|4.021|3.644|3.042|3.042|3.667|280|
|S09|9.570|100.000|6.891|7.782|6.386|5.661|5.660|6.533|420|
|S10|6.070|0.362|3.622|4.288|3.773|3.186|3.186|3.836|292|

|方法|十份加权 bpw|去掉 S01 后 bpw|模型 <6.5|层 <6.5|
|---|---:|---:|---:|---:|
|Fixed8 → Wide9 → U8S|8.089|6.904|7/10|237/360|
|直接 XOR+C4|6.485|5.634|7/10|240/360|
|按基座指数分表重排 XOR+C4|5.943|5.216|7/10|246/360|
|T2+C4|5.624|4.856|7/10|281/360|
|C4 分离低位和扩展位|5.898|5.038|7/10|251/360|
|分级主码，4/8/16 位扩展|5.266|4.711|9/10|310/360|
|指数条件主码与后缀，XOR|5.405|4.807|8/10|297/360|
|指数条件主码与后缀，原始位模减|4.5808|4.0203|9/10|324/360|
|指数条件主码与后缀，有序 ULP|4.5812|4.0207|9/10|324/360|
|原始位模减 + 双字节流 rANS|4.544|4.002|9/10|322/360|
|T2 + 双字节流 rANS|4.558|4.010|9/10|322/360|

主结果始终含 S01。去掉 S01 一列用于检验单份继续预训练样本对均值的影响。双字节流 rANS 是离线容量对照。原始位模减与有序 ULP 的条件主码格式相差约 0.0074% 字节，两者在 S02–S10 的全部 324 层均低于目标，最高一层约 6.379 bpw。S01 最容易压缩的层仍达 8.989 bpw。通过层数按四组投影合计，一层通过不表示每个投影通过。

![大于 127 ULP 的占比、固定成对编码和有序 ULP 条件主码逐层比较](../results/q8_survey/layers.svg)

### 12.4 对在线解码的含义

1. **按单值留出例外表示。** 在 S03 上，Wide9 的块超限率为 6.58%，整矩阵回退使 59.18% 的权重走 U8S。第 14 层 Gate/Up 只有 1 / 196,608 个块超限，仍使 100,663,296 个权重全部回退。全部 1,440 个投影中，Fixed8 和 Wide9 的失败块数都等于字典外增量超过总槽数的块数。仅调整长短槽比例无法解决这些失败。
2. **对比块内实际字节。** 以 16×32 块的主码、4 B 偏移和补齐后缀合计，矩阵头和表另计。两种减法的块大小 P50 / P99 / P99.9 都是 264 / 648 / 764 B，直接 XOR 为 320 / 724 / 792 B。只看 S02–S10，两种减法是 256 / 400 / 456 B，XOR 是 312 / 452 / 500 B。相同 416 B 的块预算相当于 6.5 bpw，这九份模型中有序差和 XOR 各有 0.497% 和 7.018% 的块超出预算。预算只用于比较，编码器没有在此截断。
3. **保留独立的大块处理。** 十份中所有后缀单独超过 512 B 的块都来自 S01。有序差有 729,360 个这样的块，最大后缀 788 B。即使单独处理 S01，其余模型的最大块总量仍为 580 B。S07 的 C4 比条件主码稍小，2.688 对 2.712 bpw，适合保留作高零值率对照。
4. **有序差作参照，原始位模减作简化候选。** 原始位模减回读时可以省去 BF16 单调序号的来回映射。固定主码给出了主流的直接地址，后缀仍依赖指数查表和块内偏移计算。只有 H20 融合实测才能判定是否达到 cuBLAS 有效带宽的 90%。本次未改在线实现。

[全部方法](../results/q8_survey/methods.csv) · [逐模型](../results/q8_survey/summary.csv) · [逐层](../results/q8_survey/layers.csv) · [512 值块字节分布](../results/q8_survey/blocks.csv) · [固定布局回退](../results/q8_survey/pair_matrix.csv) · [CPU 复现](../graftserve-code/experiments/q8_survey/README.md)

## 13. Qwen3-14B 与 32B 的 C 差分压缩率

**样本。** 2026 年 12 月 25 日冻结两个独立抽样框。按发布账号和仓库名以种子 20261225 分别排序，每个规模取十个账号，每账号一份 BF16 微调。入选依据和固定版本见 [14B 清单](../results/qscale/14/models.json) 和 [32B 清单](../results/qscale/32/models.json)。公开全参标签、模型卡与训练记录的证据强弱不同。32B S10 只有发布者的全参标签，三个 DCAgent 相关账号可能属于同一团队。保留所有预选模型，不按压缩率筛样。编号独立于 8B，两个规模的 S01 均为 yueqis 30K SFT。

**方法。** sgpu03 按分片 SHA-256 核验后，逐层将七个线性矩阵合并成 QKV、O、Gate/Up、Down，使用 [C 成对编码器](../graftserve-code/experiments/q8_gpu/c/codec.cpp) 打包、解码并逐位比较。只统计这些矩阵。容量包含常用表、索引、修正、回退和对齐，按总元素数加权。三层抽样对照取 14B 第 0、20、39 层和 32B 第 0、32、63 层。[脚本与复现](../graftserve-code/experiments/qscale/README.md)

**[全层结果](../results/qscale/totals.csv)。** sgpu03 完成原定 20 份和一份预登记备选，共 4,416 个投影矩阵，逐位回读一致。下表中的倍数为 16 除以加权差分码率，基座另外占用 16 bpw。目标是平均差分严格小于 6.5 bpw。各行共享部分样本，不能跨行合计。

|规模和统计范围|平均 bpw|模型中位数 bpw|相对 BF16|模型达标|层达标|
|---|---:|---:|---:|---:|---:|
|14B 原抽样|5.0081|5.1131|3.195×|10/10|386/400|
|32B 原抽样，含一份全 NaN|8.1218|5.9898|1.970×|6/10|392/640|
|32B 原抽样去掉全 NaN|6.7394|5.8254|2.374×|6/9|392/576|
|32B 去掉全 NaN 并加入框外备选|6.5085|5.3802|2.458×|7/10|456/640|

**失效样本和补样。** 32B S08（aigise）的 256 个线性矩阵逐一与同长度、每个 BF16 都为 0x7fc0 的字节串有相同的 SHA-256。全部包采用完整回退，码率为 20.563 bpw。原始记录保留，统计可用权重时单独剔除。未检查该模型的 embedding 和归一化参数。按实验前登记的[备选](../results/qscale/32/alternates.json)，另两个候选与主样本发布账号重复，故用来自不同发布者的 SungJoo（alt03，结果编号 S11）作单独补样对照。模型卡明确全参、3,208 步训练，缺少原抽样框要求的标签。其全层为 4.4301 bpw。补样后仍比 6.5 多 0.00849 bpw。

**分布。** 32B 中 S03、S06、S09 的全层平均分别为 7.037、7.893、15.834 bpw，未按结果排除。S03 的首、中、末三层平均为 6.437 bpw，仅用三层会误判。S09 有 98.59% 的 BF16 位模式较基座发生变化，45.84% 的权重对使用完整修正。S06 的每层均在 7.117 bpw 以上。14B 的十份模型均值均低于 6.5，仍有 14 层达到或超过该值。[14B 模型](../results/qscale/14/capacity.csv) · [14B 逐层](../results/qscale/14/layers.csv) · [32B 模型](../results/qscale/32/capacity.csv) · [32B 逐层](../results/qscale/32/layers.csv)

上述结果来自 CPU 统计，未用抽样层推断全层码率或速度。

### 13.1 Qwen3-14B 与 32B 的全层 ULP 分布

2026 年 12 月 28 日在 sgpu03 上用 CPU 重扫 §13 的固定版本。参考分别为 `Qwen/Qwen3-14B` 和 `Qwen/Qwen3-32B`。每层取 Q、K、V、O、Gate、Up、Down 的全部 BF16 权重。14B 每份 40 层、13,212,057,600 个元素，32B 每份 64 层、31,205,621,760 个元素。不含词嵌入、输出头和归一化参数。

按 §12 的定义，用微调权重的 BF16 单调序号减去同位置参考权重的序号，再取绝对值。正负零相距 1，跨符号不回绕。保留距离为零的元素，将各投影的精确频数相加后取最近秩分位数。两组单独计算。32B S08 仅复核了归档的 256 个目标矩阵摘要，全部与等长的全 NaN 字节串一致，无有效 ULP，从分母中排除。

|规模和范围|不变|≤1 ULP|≤7 ULP|P50|P90|P95|P99|P99.9|>127 ULP|变号|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|14B 原抽样 10 份|50.77%|73.51%|93.18%|0|5|11|57|28,650|0.458%|0.152%|
|32B 原抽样有效 9 份|37.14%|57.13%|81.50%|1|20|49|336|30,260|2.132%|0.722%|
|32B 有效 9 份加原备选 S11|42.96%|60.99%|83.06%|1|18|45|301|30,242|1.986%|0.675%|

**14B。** 10 份的 P50 均为 0 或 1，P99 为 11–109。S06（Tool-Deference）超过 127 ULP 的比例最高，为 0.856%。S08（akshay-sked）有 95.66% 的权重未变，P95 为 0，P99.9 仍达 28,342。两个规模的 S08 来自不同发布者。

**32B。** S09（nyu-dice-lab 的 VeriThoughts）仅 1.41% 的权重未变，P50 / P90 / P99 为 25 / 182 / 30,242。其 13.575% 的权重超过 127 ULP，占原抽样有效 9 份中这一尾部的 70.75%。这份模型计入主结果。其余 8 份合并的 P99 为 88，超过 127 ULP 的占 0.702%。这是对 S09 影响的补充分析。

**变号。** 在两组原抽样有效权重中，超过 1,023 ULP 的位置均有约 99.22% 变号。阈值改为 127 ULP 后，变号只占 33.25% 和 33.87%。接近零的权重越过零点时可能跨过大量 BF16 序号，ULP 长尾不能直接解释为同等大的浮点绝对误差。

|规模|逐模型图|模型与汇总|区间占比和累计占比|四类投影|精确计数|
|---|---|---|---|---|---|
|14B|[分布图](../results/qscale/14/ulp.png)|[模型表](../results/qscale/14/ulp_models.csv)|[分桶](../results/qscale/14/ulp_bins.csv)|[投影表](../results/qscale/14/ulp_groups.csv)|[直方图](../results/qscale/14/ulp_hist.csv.gz)|
|32B|[分布图](../results/qscale/32/ulp.png)|[模型表](../results/qscale/32/ulp_models.csv)|[分桶](../results/qscale/32/ulp_bins.csv)|[投影表](../results/qscale/32/ulp_groups.csv)|[直方图](../results/qscale/32/ulp_hist.csv.gz)|

**[复现和校验](../graftserve-code/experiments/qscale/README.md#只统计有序-ulp-分布)。** 含备选在内，20 份有效模型的 4,160 个投影中未检测到 NaN 或无穷大。基座和目标矩阵 SHA-256、变化数、P50、P90、P99、P99.9 和最大距离均逐一匹配上次扫描。两组各四份数据文件在 sgpu03 和本地独立汇总后逐字节一致。原始投影计数和日志位于本地 `gpu-runs/qscale-ulp-1228/`。本轮临时权重已释放。

### 13.2 三种规模的绝对 ULP 累计分布

![8B、14B、32B 原抽样有效微调模型的绝对 ULP 经验 CDF](../results/qscale/ulp_cdf.png)

横轴按 `log₂(1 + t)` 排列，刻度标出绝对 ULP 距离 t，纵轴为距离不超过 t 的权重比例。左图覆盖 0–31 ULP，右图从 31 ULP 起放大纵轴。8B 使用 §12 的 10 份样本，在 sgpu03 从 1,440 个投影的归档计数恢复[逐模型直方图](../results/q8_survey/ulp_hist.csv.gz)。14B 和 32B 分别取 §13.1 的原抽样有效 10 份和 9 份，32B 未加入 S11。

在 7 ULP 以内，8B、14B、32B 的占比分别为 78.90%、93.18%、81.50%。[敏感性分析](../results/qscale/ulp_cdf_sensitivity.png)单独去掉 8B S01 FormalMath 和 32B S09 VeriThoughts 后，分别为 86.51%、93.18%、89.19%。三组微调任务不同，不能据此推断模型尺寸的因果效应。[原样本矢量图](../results/qscale/ulp_cdf.svg) · [敏感性分析矢量图](../results/qscale/ulp_cdf_sensitivity.svg) · [绘图脚本](../graftserve-code/experiments/qscale/ulp_cdf.py)

### 13.3 基座权重绝对值与大 ULP 的联合分布

2026 年 12 月 28 日在 sgpu03 逐位置复扫 §13.1 的相同版本和投影。记 D 为微调前后 BF16 有序序号差的绝对值。沿用 8B 的分界，取基座绝对值严格小于 2⁻¹⁰（约 0.000977）的权重为小权重，D > 127 为大差分。每个模型的每个位置计一次，先合并计数再相除。**覆盖率**表示全部大差分中有多少落在小权重上。各模型大差分数量不同，合并时对结果的影响也不同。

![各规模全部基座权重和大差分位置的基座绝对值累计分布](../results/qscale/ulp_magnitude.png)

|范围|小权重占比|大差分覆盖率|大差分位置的基座绝对值中位数|第 90 百分位|覆盖 90% 大差分需选的权重占比|
|---|---:|---:|---:|---:|---:|
|14B 原抽样 10 份|5.91%|99.92%|7.58×10⁻⁵|2.98×10⁻⁴|2.40%|
|32B 原抽样有效 9 份|5.23%|48.25%|1.07×10⁻³|6.10×10⁻³|23.83%|
|32B 去掉 S09 的 8 份|5.23%|94.03%|1.73×10⁻⁴|7.55×10⁻⁴|4.23%|
|32B 仅 S09|5.23%|29.32%|2.08×10⁻³|7.17×10⁻³|27.38%|

最后一列按基座绝对值从小到大选，计入分位点上所有相同的 BF16 值。图中每条曲线都以自己的位置总数为分母，竖线对应 2⁻¹⁰。[矢量图](../results/qscale/ulp_magnitude.svg)

**14B。** 605,268,723 个大差分中有 604,804,272 个落在小权重上。逐模型覆盖率为 99.46%–100%，按层合并十份后，40 层的覆盖率均超过 99.84%。小权重中有 7.74% 发生大差分，其余权重中仅有 0.000374%。即使只看符号位未变的大差分，小权重仍覆盖 99.89%。

**32B。** 5,987,994,193 个大差分中有 2,889,096,355 个落在小权重上。逐模型覆盖率的中位数为 99.30%。S09（VeriThoughts）占全部大差分的 70.75%，自身覆盖率仅 29.32%。其余八份逐模型为 88.58%–100%，按层合并八份后为 89.78%–99.31%。原抽样九份中，小权重出现大差分的比例为 19.68%，其余权重为 1.16%。小权重更容易出现大差分，但总数只占约二十分之一，覆盖不到整组大差分的一半。把绝对值门槛放宽至 2⁻⁸，选中 16.23% 的权重，覆盖率升到 80.04%。

**阈值和计数口径。** 固定小权重界限 2⁻¹⁰，前四列分别统计各距离阈值以上的位置覆盖率。最后一列按全部位置的绝对 ULP 距离之和计算，跨零时大量序号会放大这一指标。它无法直接衡量浮点绝对误差或压缩字节的贡献。

|范围|D > 7|D > 31|D > 127|D > 1,023|小权重占 ΣD 的比例|
|---|---:|---:|---:|---:|---:|
|14B 原抽样 10 份|45.95%|88.71%|99.92%|99.996%|97.10%|
|32B 原抽样有效 9 份|16.70%|28.61%|48.25%|57.04%|55.16%|
|32B 去掉 S09 的 8 份|26.24%|62.68%|94.03%|98.92%|95.39%|
|32B 仅 S09|6.38%|11.15%|29.32%|40.18%|38.96%|

同口径回算 [8B 已归档的指数分档](../results/q8_survey/exponents.csv)，小权重占 5.05%，原抽样十份对 D > 127 的覆盖率为 36.17%，去掉 S01 FormalMath 后为 89.75%。

|规模|逐模型与合并结果|按基座指数分档|按基座绝对值、变号和距离位数的联合计数|
|---|---|---|---|
|14B|[模型表](../results/qscale/14/ulp_magnitude.csv)|[指数表](../results/qscale/14/ulp_exponents.csv)|[NPZ](../results/qscale/14/ulp_magnitude.npz)|
|32B|[模型表](../results/qscale/32/ulp_magnitude.csv)|[指数表](../results/qscale/32/ulp_exponents.csv)|[NPZ](../results/qscale/32/ulp_magnitude.npz)|

**[复现和校验](../graftserve-code/experiments/qscale/README.md#基座权重绝对值与大-ulp-的联合分布)。** 32B S08 的 256 个归档摘要仍全部匹配全 NaN。备选 S11 单独覆盖 99.99995%，将它加入原抽样九份后合计覆盖 49.99%。含备选的 20 份有效模型共 4,160 个投影，逐一核对基座和目标的 SHA-256。新扫描的有向差分直方图和变号数与 §13.1 逐项一致。两组各三份数据文件在 sgpu03 和本地独立汇总后的 SHA-256 均相同。逐矩阵计数和日志在本地 `gpu-runs/qscale-magnitude-1228/`，本轮临时权重已释放。

### 13.4 小基座权重的空间局部性

2026 年 12 月 29 日在 sgpu03 用 CPU 扫描 §12 和 §13 的三个官方参考模型。按每层 Q、K、V、O、Gate、Up、Down 七个原始矩阵分别统计，共 980 个矩阵。每个基座位置只计一次。小权重定义为绝对值严格低于 2⁻¹⁰，层号从 0 开始。**小权重在早期 MLP 的特定通道上呈条带状集中。控制每行或每列的小权重数量后，全模型的近邻效应很弱。**

![各模型第 2 层 Gate、Down 和中间层 Gate 的小权重位置](../results/qscale/locality/windows.png)

深色为小权重。固定展示每个矩阵左上角 128×256 个元素，图内百分比按窗口计算。下表使用全矩阵。第 1–5 层是观察到密度峰值后选取的描述性对照，包含 5 层。[全层图](../results/qscale/locality/layers.png) · [逐层数据](../results/qscale/locality/layers.csv)

|基座|全体小权重占比|第 2 层小权重占比|第 1–5 层占全部权重|第 1–5 层占全部小权重|其余层小权重中四邻都不小的比例|
|---|---:|---:|---:|---:|---:|
|8B|5.05%|30.99%|13.89%|48.10%|87.98%|
|14B|5.91%|39.75%|12.50%|50.79%|86.85%|
|32B|5.23%|38.49%|7.81%|37.70%|85.31%|

**[通道方向](../results/qscale/locality/mlp.csv)。** Gate 和 Up 的行对应 Down 的列。对齐第 2 层的 MLP 中间通道，按每个通道的小权重占比计算 Pearson 相关。14B 的 Gate–Up、Gate–Down、Up–Down 分别为 0.990、0.988、0.991，32B 分别为 0.992、0.988、0.991。两个规模在该层的 Gate 均有一半以上的行至少半数权重很小，这些行分别覆盖该投影 92.37%、92.64% 的小权重。

**[邻近位置](../results/qscale/locality/lags.csv)。** 以下是已知一个位置小、相隔指定下标距离的另一个位置也小的条件概率。横向沿同一行，纵向沿同一列，两个方向均计数，边界不回绕。随机对照为每个原始矩阵内、每行内或每列内分别打乱的精确期望。已知起点小会更常选到高密度矩阵，因此矩阵内打乱后的条件概率也高于全模型小权重占比。

|基座|横向相邻|横向距离 128|矩阵内打乱后横向相邻|行内打乱后横向相邻|纵向相邻|列内打乱后纵向相邻|
|---|---:|---:|---:|---:|---:|---:|
|8B|28.37%|28.30%|16.61%|28.34%|20.59%|20.52%|
|14B|33.12%|33.06%|19.94%|33.12%|24.17%|24.15%|
|32B|25.21%|25.14%|15.71%|25.18%|19.15%|19.04%|

进一步收紧至 2⁻¹² 或 2⁻¹⁴，14B 和 32B 横向相邻实测与行内打乱期望的差距均小于 0.05 个百分点。个别投影仍有局部结构，例如 32B Q 的纵向相邻为 5.91%，列内打乱为 4.79%。[逐投影及三个阈值](../results/qscale/locality/summary.csv)

**[16×32 编码包](../results/qscale/locality/blocks.csv)。** 按当前 C 编码的对齐方式，每包 512 个位置。14B 的包内小权重数 P50 / P99 为 17 / 271，32B 为 18 / 244。14B 共 25,804,800 包，仅 1 包不含小权重。32B 共 60,948,480 包，仅 3 包不含小权重。用包内有无小权重筛选编码路径几乎无法排除任何包。按各投影自身均值计算的包内计数均方根偏差分别为 12.98 和 11.26，随机置换整行与整列的理论值为 12.92 和 10.70，逐元素打乱为 4.92 和 4.75。

**[与大 ULP 的关系](../results/qscale/locality/ulp_layers.csv)。** 用 §13.3 的联合计数核对同一批矩阵。第 1–5 层在 14B 原抽样十份和 32B 原抽样有效九份中分别贡献 24.32%、10.90% 的 >127 ULP 差分，均低于它们占全部小权重的比例。32B 去掉 S09 后为 9.06%。仅按基座小权重密度推算某层需要的差分修正容量会有偏差。

**[复现与检查](../graftserve-code/experiments/qscale/README.md#小基座权重的空间局部性)。** 三组共 51,363,446,784 个元素，三个阈值的小权重数均与旧指数表一致。14B、32B 分别按原始投影组合核对历史基座 SHA-256 和各微调模型逐矩阵的小权重数。sgpu03 与本地的六个 CSV、窗口掩码及六个原始计数文件的 SHA-256 一致。五项合成测试覆盖跨字边界、固定条纹、随机矩阵、穷举打乱方差及 BF16 阈值。原始计数在本地 `gpu-runs/qscale-locality-1229/raw/`，本轮 14B 和 32B 临时权重已释放。

### 13.5 大 ULP 的层间分布

2026 年 12 月 29 日复用 §12 与 §13.3 的 sgpu03 逐投影计数。每个模型每个绝对有序距离 D > 127 的位置计一次，先按层合并，再除以该组全部大差分数。各层线性权重数量相等，连续五层的均匀基准为 5 除以层数。层号从 0 开始。32B 原抽样排除全 NaN 的 S08，备选 S11 只进入补样组。

![大差分的逐层贡献及各微调模型相对层均值的倍数](../results/qscale/locality/ulp_by_layer.png)

上图按基座绝对值是否低于 2⁻¹⁰ 分色。下图每行按该微调模型自己的层均值归一化，红色代表大差分更多，蓝色代表更少。两个面板的纵轴刻度不同。

|范围|均匀时五层占比|贡献最高的连续五层|贡献最高的连续十层|覆盖一半最少连续层数|覆盖九成最少连续层数|
|---|---:|---:|---:|---:|---:|
|8B 十份|13.89%|0–4，19.16%|1–10，30.94%|18/36|32/36|
|14B 十份|12.50%|1–5，24.32%|0–9，34.85%|18/40|36/40|
|32B 原抽样有效九份|7.81%|0–4，11.19%|43–52，18.99%|30/64|58/64|
|32B 去掉 S09 的八份|7.81%|43–47，9.89%|42–51，19.39%|30/64|58/64|

**14B 的早期峰值跨模型较稳定。** 十份中八份以第 1–5 层为贡献最高的连续五层，S07 为 20–24，S09 为 0–4。合并后第 2 层最高，占 6.92%，第 6–39 层单层贡献落在 1.99%–2.35%。即便允许挑选不相邻的层，覆盖一半仍需 17 层。

**32B 有两处峰值。** 九份中四份的最高连续五层在第 0–5 层内，另五份在第 42–52 层内。合并后第 2 层最高，占 2.93%。第 1–5 层和 43–52 层的大差分中，小基座权重分别占 75.22% 和 40.36%。去掉 S09 后相应比例为 98.86% 和 89.98%。即便允许不连续选择，原抽样也需 28 层才能覆盖一半。

**小权重密度和大差分贡献的差别。** 在 14B 第 1–5 层，只有 3.71% 的小权重发生大差分，其余层为 11.91%。32B 分别为 8.87% 和 26.22%。因此 §13.4 的小权重条纹不能直接预测某层会产生多少大差分。若只统计小权重上的大差分，14B、32B 的第 1–5 层贡献分别为 24.33% 和 17.00%。若按所有 D > 127 位置的距离之和计，分别为 24.13% 和 11.49%。

[逐层计数](../results/qscale/locality/tail_layers.csv) · [窗口与覆盖率](../results/qscale/locality/tail_concentration.csv) · [矢量图](../results/qscale/locality/ulp_by_layer.svg) · [复现](../graftserve-code/experiments/qscale/README.md#大-ulp-的层间分布)。三种阈值下的模型计数均与归档直方图一致。另用逐窗口枚举复核全部 180 组分布的峰值和覆盖层数。

### 13.6 原始 C 与定长 ULP 主码

沿用 §13.2 的原抽样有效模型。只计各变体全部线性层的差分，按权重数加权，基座另计。**原始 C** 用 §13 的 [8/9 位成对编码器](../graftserve-code/experiments/q8_gpu/c/codec.cpp)，计入表、目录、修正、回退、对齐与保护区。2026 年 12 月 29 日在 sgpu03 核对 8B 基座与 S01 六个分片的 SHA-256，补做 [S01 的 144 个投影](../results/qscale/c_8b_s01.csv)的 CPU 打包和逐位回读。S01 为 16.7910 bpw，保留其实际字节。S02–S10 沿用[原始 C 记录](../results/qscale/c_8b_s02_s10.csv)。

**定长主码**借用 ZipServ 的保留码思路，对有符号 ULP 差分编码。每个权重占 b 位，留一个码表示例外，分别直接覆盖 ±7、±15、±31、±63，含零。例外另存 16 位目标 BF16。按直方图计算的净码率为 `b + 16 × P(|ΔULP| ≥ 2^(b−1))`。没有实包，未计目录、对齐和保护区。若每 512 个权重加一个 32 位偏移，各档增加 0.0625 bpw。未测解码速度。

|样本|C 实包 bpw|4 位|5 位|6 位|7 位|每个模型独立选一档|
|---|---:|---:|---:|---:|---:|---:|
|8B 原抽样 10 份|7.0793|7.3766|7.2841|7.5220|7.9411|6.5799|
|14B 原抽样 10 份|5.0081|5.0918|5.5572|6.2833|7.1437|5.0900|
|32B 有效 9 份|6.7394|6.9606|6.9050|7.1522|7.6421|6.1061|
|8B S02–S10|6.0002|6.1579|6.1248|6.5726|7.2897|5.7773|
|32B 有效样本去掉 S09|5.6026|5.7303|5.8758|6.4392|7.2209|5.4929|
|32B 有效样本加备选 S11|6.5085|6.7104|6.7488|7.0615|7.5949|5.9414|

三个规模各统一一种位宽时，原始 C 比各自最省的定长方案少用 2.81%、1.64%、2.40% 的字节。允许每个模型独立选宽后，32B 的 S09 选 7 位，其余八份中五份选 4 位、两份选 5 位、一份选 6 位。含 S09 的九份平均加上述偏移后为 6.1686 bpw。

从主仓库根目录运行 `python3 -B graftserve-code/experiments/qscale/fixed_ulp.py`，可从逐投影字节数和三份绝对 ULP 直方图复算[逐模型及汇总结果](../results/qscale/fixed_ulp.csv)。表中 `_x` 表示 16 除以 bpw，`_pct_bf16` 表示占 BF16 字节的百分比。例外数已与 8B 的 `ulp_models.csv` 及 14B、32B 的 `ulp_bins.csv` 逐项核对。
