# AI 协作项目

Codex、Antigravity 和 Gemini 共用这个目录。把代码、文档和需要交接的材料放在这里，下一位助手就能从同一份文件继续工作。

## 打开项目

| 工具 | 打开方式 |
| --- | --- |
| Codex | 在桌面端把本文件夹添加为本地项目，或在本目录的终端运行 `codex`。 |
| Antigravity | 在 Projects 中选择本文件夹。要直接修改这里的文件，请使用 Local 模式。终端也可以在本目录运行 `agy`。 |
| Gemini Mac 版 | 如果账号有“任务”（Task）功能，进入“已连接的文件夹”（Connected folders），点击“添加 Mac 文件夹”，选择本目录。可让 Gemini 先读 `AGENTS.md`。 |
| Gemini 网页版 | 在“添加文件 → 更多上传选项 → 导入代码”中粘贴仓库网址，按提示关联有权访问这个私有仓库的 GitHub 账号。也可以选择“上传文件夹”。要查看后续修改，重新导入即可。 |
| Gemini CLI | 已安装 CLI 的环境可以在本目录运行 `gemini`。输入 `/memory show` 可查看加载的项目约定。 |

## 在设备之间同步

如果新设备已配置 GitHub SSH，可以直接克隆并进入项目目录。

```sh
git clone git@github.com:songlkkevin/shared-ai-project.git
cd shared-ai-project
```

使用 HTTPS 或 GitHub Desktop 时，登录有访问权限的 GitHub 账号，从仓库页面的 **Code** 菜单克隆。打开 [songlkkevin/shared-ai-project](https://github.com/songlkkevin/shared-ai-project)。

在已有副本里，开始工作前运行 `git pull --ff-only`。完成修改后，用 `git add <文件>` 和 `git commit -m "说明本次修改"` 提交，再运行 `git push`。其他设备下次拉取时就能得到这次修改。

## 共享约定

在 [AGENTS.md](AGENTS.md) 中维护项目约定。Codex 和 Antigravity 会读取它，[GEMINI.md](GEMINI.md) 将同一份内容引入 Gemini CLI。
