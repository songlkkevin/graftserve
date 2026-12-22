# GraftServe 实验记录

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

[算子与复现](../graftserve-code/kernels/README.md) · [主实验计时](../results/decode/timings.csv) · [五轮复测](../results/decode/repeats.csv) · [硬件计数器](../results/decode/traffic.csv) · [后续调优](../results/decode/trial_timings.csv) · [逐矩阵字节数](../results/decode/rates.csv) · [分层容量](../results/decode/capacity.csv)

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

另一个对照将上游压缩根直接接入[自研解码器](../graftserve-code/kernels/zip_root.cuh)。沿用 64×64 块内的分区索引、三个指数位图和两条数据流。每个 warp 用 popcount 和前缀和定位普通值与例外，再把恢复的 BF16 对交给 MMA。Qwen3 根从 201.33 MB 降至 142.90 MB，G=4 同用通用 U8S 时，BF16 根的 433.5 µs 增至 961.9 µs。Llama 同组从 728.0 增至 1370.1 µs。压缩根能省读量，当前直接解析位图的成本较高。

### 后续调优与回退边界

**独立压缩对照改变了选择。** Direct12 省掉常见指数中的四个固定位，例外保存完整 BF16，每个模型独立编码，复用同一套 MMA、输入打包和归约。在 `side12` 的单轮固定配置中，四变体各一行分别为 200.0 / 236.3 µs，达到同轮 cuBLAS 的 1.256× / 1.241×。这部分速度收益来自独立压缩，不能归功于共享根。下表为额外调优的两组统一配置，未跨多组取最小值。

| 每模型行数 | 配置 | Qwen3 Direct12 / cuBLAS µs | 加速比 | Llama Direct12 / cuBLAS µs | 加速比 |
|---|---|---:|---:|---:|---:|
| 1 | 预取 S4 U8 | 196.5 / 251.4 | 1.280× | 234.9 / 294.5 | 1.253× |
| 8 | 预取 S4 U8 | 205.4 / 254.8 | 1.241× | 245.1 / 297.6 | 1.214× |
| 16 | WGMMA 64 列 U8 | 233.8 / 256.1 | 1.095× | 288.1 / 302.2 | 1.049× |
| 32 | WGMMA 64 列 U8 | 305.3 / 269.6 | 0.883× | 352.4 / 320.7 | 0.910× |

输入按原始 BF16 直接异步搬到共享内存，WGMMA 的四个 warp 共享 X。实现见 [hopper.cu](../graftserve-code/kernels/hopper.cu)，矩阵描述符遵循 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor)。表中调优点各采样 31 次，side12 各采样 51 次，另有参数扫描，尚无配套硬件计数器和五种子复测。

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

## 8. Direct12 基座与 U8S 差分

[实现与复现](../graftserve-code/kernels/README.md#direct12-基座与-u8s-差分) · [容量与位宽](../results/decode/r12/widths.csv) · [活跃模型组合](../results/decode/r12/workloads.csv) · [五轮复测](../results/decode/r12/repeats.csv) · [逐项计时](../results/decode/r12/timings.csv) · [实测 DRAM 读写](../results/decode/r12/traffic.csv)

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
