# graftserve

Codex、Antigravity 和 Gemini 共用这个目录。在父仓库维护协作文档和交接材料，在子模块 `graftserve-code/` 开发代码。

## 打开项目

| 工具 | 打开方式 |
| --- | --- |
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

在已有副本里，开始工作前运行 `git pull --ff-only`，再用 `git submodule update --init --recursive` 获取父仓库记录的代码版本。完成修改后，用 `git add <文件>` 和 `git commit -m "说明本次修改"` 提交，再运行 `git push`。其他设备下次拉取时就能得到这次修改。

## 共享约定

在 [AGENTS.md](AGENTS.md) 中维护项目约定。Codex 和 Antigravity 会读取它，[GEMINI.md](GEMINI.md) 将同一份内容引入 Gemini CLI。
