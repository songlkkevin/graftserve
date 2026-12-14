---
description: 运行 GPU 实验并打包结果
argument-hint: "<实验命令或任务>"
---

从父仓库根目录用 `bash graftserve-code/tools/gpu-run.sh` 执行用户任务 $ARGUMENTS。任务不明确时先确认。
将指标写入 `$GRAFTSERVE_RESULTS`，报告退出码、关键结果和下载路径。平台端只拉取代码，不执行 `git push`。
