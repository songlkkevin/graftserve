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

**变换与编码。** T2 对 BF16 做单调 ULP 模减与 ZigZag，BitX 拆分指数和符号尾数的异或值。固定双流 rANS-64，T2 相对 BitX 的整模型平均差分在 Qwen3 和 Llama 上分别减少 **10.80%** 和 **8.94%**。T2 + C4 相对 BitX + ANS 分别多 **6.10%** 和 **4.58%**。C4 每 256 个权重可独立定位，rANS 每组 32,768 个。选 C4 开发融合算子的依据是访问粒度，GPU 性能待测。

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
