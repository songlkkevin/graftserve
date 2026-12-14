# GraftServe 已验证实验数据存档

> 第二轮编码评测的源码和原始结果已归档至 [experiments/](../experiments/)。早期 V100 原型测试已移入 `backup/`。

## 1. Motivation：gKSM 在 FFT 模型上的去重率
- 绝大多数全量微调（FFT）模型的页级精确去重率 **`< 1%`**。

## 2. 首轮摸底（G=32 分组定长 BitPack）：XOR vs ULP & 谱系分支
范围：Qwen2.5-7B（`[0,9,18,27]` 层）、Llama-3.1-8B（`[0,10,20,31]` 层），每组 4-bit 位宽头。

| 家族 | 微调模型 | XOR (vs Pre) | ULP (vs Pre) | ULP (vs `instruct`) | rANS-64 (vs Pre) | 谱系结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen** | `qwen-instruct` | 10.84 | 9.56 | — | — | Instruct 支根 |
| | `qwen-orz` (base 直训) | 6.69 | 5.17 | **9.57 (+85.0%)** | 2.62 | 跨支严重膨胀 |
| | `qwen-huatuo` (inst 后代) | 10.97 | 9.72 | **7.72 (-20.6%)** | — | 同支更省 |
| | `qwen-openthinker` (inst 后代) | 11.88 | 10.81 | **10.28 (-4.8%)** | — | 同支更省 |
| | `qwen-shisa` (inst 后代) | 11.55 | 10.41 | **9.65 (-7.3%)** | — | 同支更省 |
| **Llama** | `llama-instruct` | 12.58 | 11.66 | — | 7.62 | Instruct 支根 |
| | `llama-guard` (base 直训) | 8.10 | 6.52 | **11.68 (+79.1%)** | — | 跨支严重膨胀 |
| | `llama-hermes` (base 直训) | 11.46 | 10.29 | **11.94 (+16.0%)** | — | 跨支膨胀 |
| | `llama-twin` (base 直训) | 11.41 | 10.24 | **12.15 (+18.7%)** | — | 跨支膨胀 |
| | `llama-openscholar` (inst 后代) | 12.98 | 12.16 | **9.92 (-18.4%)** | — | 同支更省 |

*结论：ULP 稳定优于 XOR `0.8–1.6 bpw`；`G=32` 受组内异常值拖累；同族模型存在显著谱系分支效应。*

## 3. 第二轮全量无损评测（C1–C5，10 主配对 × 8 层 × 7 线性层）
- 本地归档含 [C++ 评测器](../experiments/eval_spec.cpp)、[Python 评测脚本](../experiments/run_full_spec.py) 和 [原始结果 JSON](../experiments/spec_results.json)（10 个主配对、4 个附录配对）。
- 三个原件位于 `sgpu03:~/.gemini/antigravity-cli/brain/9666c693-0cd9-4818-84cf-8e3b9e0647c3/scratch/`。评测脚本从该目录加载 `libeval_spec.so`，从 `sgpu03:~/mfs/zipllm-gksm-20261203/` 读取 `measure.py` 和 `weights/`。
- 校验：`ASSERT PASS: T2 / T3 / C1 / C3 / C4 max_abs_uint16_diff == 0`（随机 `[256,512]` 与真实 `(18944,3584)`）。

### 3.1 压缩率主表（bpw，含全部元数据）

| 模型 | 谱系 Base | B1 ZipServ | B2 $H$/rANS | B3 G=32 | C1-even ($b^*$, $p_{\text{out}}$) | C2 Row64 | C3 ZeroBit | **C4 $(b_1, b_2)$** | C4-3tier | C4 省 ZipServ | C4 离 rANS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen-instruct` | `qwen-base` | 11.27 | 5.41 / 5.61 | 9.47 | 7.81 (6, 6.7%) | 7.81 | 7.77 | **6.46 (4,8)** | 6.31 | 42.7% | +0.85 |
| `qwen-orz` | `qwen-base` | 11.27 | 2.02 / 2.28 | 5.16 | 4.51 (2, 8.8%) | 4.50 | 2.94 | **2.95 (0,4)** | 3.07 | 73.8% | +0.67 |
| `qwen-huatuo` | `qwen-inst` | 11.27 | 4.08 / 4.29 | 7.64 | 6.66 (4, 8.4%) | 6.66 | 5.92 | **5.16 (2,6)** | 5.04 | 54.2% | +0.87 |
| `qwen-openthinker` | `qwen-inst` | 11.27 | 5.93 / 6.12 | 10.29 | 8.48 (6, 7.7%) | 8.48 | 8.42 | **6.94 (4,8)** | 6.86 | 38.4% | +0.82 |
| `qwen-shisa` | `qwen-inst` | 11.27 | 5.46 / 5.65 | 9.56 | 7.89 (6, 7.0%) | 7.89 | 7.82 | **6.51 (4,8)** | 6.35 | 42.3% | +0.86 |
| `llama-instruct` | `llama-base` | 11.26 | 6.77 / 6.95 | 11.73 | 9.22 (8, 4.8%) | 9.22 | 9.37 | **7.92 (4,8)** | 7.87 | 29.6% | +0.97 |
| `llama-guard` | `llama-base` | 11.26 | 3.13 / 3.35 | 6.45 | 5.47 (4, 5.5%) | 5.47 | 4.50 | **4.27 (2,6)** | 4.01 | 62.1% | +0.91 |
| `llama-hermes` | `llama-base` | 11.26 | 5.98 / 6.16 | 10.34 | 8.56 (6, 8.7%) | 8.56 | 8.49 | **6.98 (4,8)** | 6.91 | 38.0% | +0.82 |
| `llama-twin` | `llama-base` | 11.25 | 5.92 / 6.11 | 10.24 | 8.51 (6, 7.7%) | 8.50 | 8.42 | **6.96 (4,8)** | 6.85 | 38.1% | +0.85 |
| `llama-openscholar` | `llama-inst` | 11.22 | 1.65 / 1.90 | 9.91 | 3.49 (0, 14.0%) | 3.49 | 2.63 | **2.65 (0,8)** | 3.06 | 76.4% | +0.75 |
| **总均值** | — | **11.26** | **4.64 / 4.84** | **9.08** | **7.06** | **7.06** | **6.63** | **5.68** | **5.63** | **49.6%** | **+0.84** |

- **跨支附录对照（改挂 Pretrained）**：`huatuo` 6.55（+1.39）、`openthinker` 7.25（+0.31）、`shisa` 6.94（+0.43）、`openscholar` 7.96（**+5.33 bpw**）。
- **T3 消融**：全模型差值 `±0.01 bpw`，舍弃 T3。
- **模块/层敏感性**：Attn vs MLP 差 `0.02–0.22 bpw`，浅/中/深层差 `0.1–0.3 bpw`；`embed`/`lm_head` 普遍更低（`qwen-orz` 1.36/1.69、`llama-twin` 0.01/0.01、仅 `llama-guard` LMHead 6.82 略高）。

### 3.2 $|d|$（ULP 绝对差）分布与 P99.9 物理成因

| 模型 | `0` | `1` | `2–7` | `8–31` | `32–255` | `>255` | P50 / P90 / P99 / P99.9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen-instruct` | 10.1% | 18.0% | 44.8% | 19.9% | 6.1% | 1.0% | 3 / 22 / 252 / 29387 |
| `qwen-orz` | 66.4% | 21.0% | 10.0% | 1.9% | 0.6% | 0.1% | 0 / 2 / 20 / 224 |
| `qwen-huatuo` | 24.8% | 30.0% | 33.5% | 8.8% | 2.4% | 0.4% | 1 / 8 / 87 / 28875 |
| `qwen-openthinker` | 7.4% | 13.6% | 42.6% | 26.1% | 8.8% | 1.5% | 5 / 31 / 478 / 29576 |
| `qwen-shisa` | 10.3% | 17.8% | 43.9% | 20.5% | 6.5% | 1.1% | 3 / 23 / 272 / 29435 |
| `llama-instruct` | 4.0% | 7.8% | 34.6% | 36.2% | 14.9% | 2.6% | 9 / 56 / 29299 / 29750 |
| `llama-guard` | 42.2% | 30.7% | 21.2% | 4.6% | 1.3% | 0.2% | 1 / 4 / 44 / 28161 |
| `llama-hermes` | 6.9% | 13.0% | 42.8% | 27.0% | 8.9% | 1.5% | 5 / 33 / 558 / 29505 |
| `llama-twin` | 7.9% | 14.1% | 41.9% | 25.6% | 8.9% | 1.6% | 4 / 31 / 462 / 29510 |
| `llama-openscholar` | 86.0% | 1.9% | 4.7% | 3.0% | 2.7% | 1.7% | 0 / 2 / 29084 / 29616 |

*注：`P99.9 ≈ 29000` 为 0 附近极小值（±1e-4）翻转符号跨过 ~113 个极小指数所致，由 COO 吸收。*

### 3.3 显存密度（严格 Depth-1 口径）与理论 HBM 流量比
- **5 FT 模型单卡显存（严格 Depth-1，多卡场景由调度器将 `Base 支` 与 `Instruct 支` 分置不同 GPU）**：
  - Qwen：原生 `76.16 GB` → `ZipServ×5` `53.66 GB` → `ZipServ(qwen-base)+C4单根` `39.42 GB`（`1.36×`）→ **以热点 `qwen-instruct` 为单根（无 `qwen-base` 流量时不存 `qwen-base`）约 `34.6 GB`**（相对 ZipServ 省 `35.5%` / `1.55×`，相对原生省 `54.5%`）。
  - Llama：原生 `80.31 GB` → `ZipServ×5` `56.49 GB` → `ZipServ(llama-base)+C4单根` `45.51 GB`（`1.24×`）；多卡按谱系分置后边际模型均摊 `~5.76 bpw`。
- **并发 $K$ 模型理论 HBM 读流量（均值 ZipServ=11.26, C4=5.68 bpw）**：
  - ZipServ Base + C4 vs `ZipServ×K`：`K=1(Base)` `100%`｜`K=2` **`75.2%` (-24.8%)**｜`K=4` **`62.8%` (-37.2%)**｜`K=8` **`56.6%` (-43.4%)**。
  - 原生 Base (16) + C4 vs `ZipServ×K`：`K=2` `96.3%`｜`K=4` **`73.4%`**｜`K=8` **`61.9%`**（相对 BF16 `16K` 省 `32%–56%`）。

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

### 路线图中四个来源的可判定性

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
