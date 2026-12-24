# graftserve

Codex、Antigravity 和 Gemini 共用这个目录。在父仓库维护协作文档和交接材料，在子模块 `graftserve-code/` 开发代码。

## 打开项目

| 工具 | 打开方式 |
| --- | --- |
| Paseo | 打开父仓库，选「项目目录」沿用本地改动。新 worktree 自动初始化子模块。 |
| WorkBuddy | 在 GPU 平台打开父仓库，使用 [`/gpu-run`](.codebuddy/commands/gpu-run.md) 运行实验。 |
| Codex | 在桌面端把本文件夹添加为本地项目，或在本目录的终端运行 `codex`。 |
| Antigravity | 在 Projects 中选择本文件夹。要直接修改这里的文件，请使用 Local 模式。终端也可以在本目录运行 `agy`。 |
| Gemini Mac 版 | 如果账号有“任务”（Task）功能，进入“已连接的文件夹”（Connected folders），点击“添加 Mac 文件夹”，选择本目录。可让 Gemini 先读 `AGENTS.md`。 |
| Gemini 网页版 | 在“添加文件 → 更多上传选项 → 导入代码”中粘贴仓库网址。也可以选择“上传文件夹”。要查看后续修改，重新导入即可。 |
| Gemini CLI | 已安装 CLI 的环境可以在本目录运行 `gemini`。输入 `/memory show` 可查看加载的项目约定。 |

## 在设备之间同步

可以通过 HTTPS 一起克隆公开的父仓库和代码子模块。

```sh
git clone --recurse-submodules https://github.com/songlkkevin/graftserve.git
cd graftserve
```

也可以从仓库页面的 **Code** 菜单克隆。打开 [songlkkevin/graftserve](https://github.com/songlkkevin/graftserve)。

已有副本运行 `git pull --ff-only && git submodule update --init --recursive`。在开发机上先推送子模块，再推送父仓库的版本指针。

## 无损压缩评测

[逐对压缩率](results/compression.csv)覆盖 Qwen3-8B 和 Llama-3.1-8B 各五个模型，每族 20 个方向。对比 T2 + ANS、T2 + C4 双档定长和 BitX + ANS。[实验结论](docs/EXPERIMENTS.md#1-同族模型两两差分) · [代码和复现方法](graftserve-code/compression/README.md)

## GPU 实验

[Decode](graftserve-code/kernels/README.md) 通过 `engine.pack(base, variants)` 一次打包，统一由 [`bank.prepare_decode(xs, ids=ids)`](graftserve-code/kernels/decode/dispatch.py) 选择计算路径。对照算子单独放在 [baselines/](graftserve-code/kernels/baselines/)。清理前的实验代码保存在两个仓库同名的 `decompress-kernel` 分支。主仓库提交 `3466eab` 绑定代码子模块提交 `20f335e`。在父仓库执行 `git -C graftserve-code show decompress-kernel:kernels/README.md` 可查看当时的全部命令，无需切换工作区。

**[仅基座 Decode](docs/EXPERIMENTS.md#11-h20-联合布局仅基座)** 可在同一份联合权重上调用 `bank.prepare_decode([x0], ids=[0])`。H20 两族中层直接提交加速中位数 1.244×，O 投影仍有回退。[分项结果](results/decode/base_only/launch.csv)

**[当前 Decode 优化目标](docs/KERNEL_GOALS.md#统一权重内存布局)** 是用一套统一的权重内存布局服务基座和任意 1–4 个同族变体。基座与入选变体各有请求。所有组合复用同一份常驻权重，允许按活跃模型数 K（含基座）特化 kernel，逐组合验证整组投影有效带宽能否达到同卡 `cuBLAS×K` 的 95%。

**[基座加任意变体子集](docs/EXPERIMENTS.md#10-h20-基座与任意变体子集)** 已覆盖每族 15 种组合和 6 种请求行数。H20 上单独执行一次投影时，直接复用准备好的命令。两族中层五轮 3,600/3,600 快于同模式 cuBLAS，加速中位数 **1.538×**，3,018 组达到 95% 有效带宽。逐投影单图回放的原始主表加速中位数为 1.446×。均为算子微基准，尚未测端到端服务吞吐。[调用与复现](graftserve-code/kernels/README.md#基座和任意变体子集) · [直接提交与图回放](results/decode/subset/launch5.csv) · [逐种子统计](results/decode/subset/README.md)

[H20 Decode 实验](docs/EXPERIMENTS.md#9-h20-四变体联合布局)使用 Direct12 基座和四份 U8S 差分。四变体各一行时，Qwen3 / Llama 中层 Gate/Up 的有效带宽为同卡 cuBLAS 的 **100.89% / 101.38%**，耗时缩短 27% / 14%。四类投影的 200 组四变体配对均达到 95%。基座同时有请求时，五模型共 189/200 组达到目标，11 组差距都出现在每模型 8 行。[代码和复现](graftserve-code/kernels/README.md#四变体联合布局) · [计时](results/decode/joint/timings.csv) · [连续四投影](results/decode/joint/stack.csv) · [v7 实测 DRAM](results/decode/joint/traffic_v7.csv)

[分离布局](docs/EXPERIMENTS.md#8-direct12-基座与-u8s-差分)保留[位宽与容量](results/decode/r12/widths.csv)、[五轮复测](results/decode/r12/repeats.csv)和[实测 DRAM 读写](results/decode/r12/traffic.csv)。

[首轮实验](docs/EXPERIMENTS.md#7-h20-共享基座的-decode-融合投影)保留定长 ULP、rANS、独立压缩与 ZipServ 对照。

1. 在 GPU 平台拉取代码，用 WorkBuddy 执行 `/gpu-run nvidia-smi -L`，或在终端运行 `bash graftserve-code/tools/gpu-run.sh nvidia-smi -L`。换成实际实验命令即可。
2. 脚本会打包版本、GPU 信息、日志、退出码和 `$GRAFTSERVE_RESULTS` 下的文件。避免在参数和日志里写入凭据。
3. 将 `Download` 指出的 `.tar.gz` 下载到 Mac 的 `gpu-runs/`，在 Paseo 选择 **Scripts → gpu-results** 查看。平台无需推送代码。

## 共享约定

在 [AGENTS.md](AGENTS.md) 中维护项目约定。Codex 和 Antigravity 会读取它，[GEMINI.md](GEMINI.md) 将同一份内容引入 Gemini CLI。
