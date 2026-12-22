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

[当前 H20 Decode 实验](docs/EXPERIMENTS.md#8-direct12-基座与-u8s-差分)使用共享 Direct12 基座和无损 U8S 差分，在寄存器中还原权重并完成投影。[代码和复现](graftserve-code/kernels/README.md) · [位宽与容量](results/decode/r12/widths.csv) · [五轮复测](results/decode/r12/repeats.csv) · [实测 DRAM 读写](results/decode/r12/traffic.csv)

[首轮实验](docs/EXPERIMENTS.md#7-h20-共享基座的-decode-融合投影)保留定长 ULP、rANS、独立压缩与 ZipServ 对照。

1. 在 GPU 平台拉取代码，用 WorkBuddy 执行 `/gpu-run nvidia-smi -L`，或在终端运行 `bash graftserve-code/tools/gpu-run.sh nvidia-smi -L`。换成实际实验命令即可。
2. 脚本会打包版本、GPU 信息、日志、退出码和 `$GRAFTSERVE_RESULTS` 下的文件。避免在参数和日志里写入凭据。
3. 将 `Download` 指出的 `.tar.gz` 下载到 Mac 的 `gpu-runs/`，在 Paseo 选择 **Scripts → gpu-results** 查看。平台无需推送代码。

## 共享约定

在 [AGENTS.md](AGENTS.md) 中维护项目约定。Codex 和 Antigravity 会读取它，[GEMINI.md](GEMINI.md) 将同一份内容引入 Gemini CLI。
