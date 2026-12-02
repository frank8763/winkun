# Stage 2026-12-02 归档与清理

用户要求的停止、复盘、GitHub归档与清理已完成。随后授权的 C/F/S 闭环已部分完成并独立审计、完整备份，C旧2/2、近期2/2，F旧2/2、近期一项成功一项行政中断，S未启动。当前无科学服务运行。最新[创新边界复核](CFS_NOVELTY_PRIMARY_REVIEW_20261202.md)和[补齐五次对照草案](CFS_COMPLETION_PLAN.md)已保存，尚未启动下一轮。

## 清理结果

68/68 个新包完成全字节读回和逐成员 SHA 核验，恢复索引也已完整读回。2,308 个复用附件沿用原完整回执，并完成本轮远端大小/SHA核对。历史 37,502 个待补路径已由本次恢复目录补齐，旧 partial 回执保留原状。

两次共释放 93,308 个本地文件、8,517,887,390 字节（7.93 GiB）。stage/runs 清理结案时逻辑大小 2,133,985,414 字节（1.99 GiB），实际分配 2,306,105,344 字节（2.15 GiB）。近期实验和仍在本地的模型保留；部分历史模型及失败证据已经远端归档，使用前需按索引恢复。后续恢复与新记录的实测大小见 CFS_EVIDENCE_REVIEW.json。

[最终核验回执](CLOSURE.json) · [第二次释放结果](SECOND_RELEASE_RESULT.json) · [第二次逐文件清单](SECOND_RELEASE_DELETED.jsonl)

## 研究结论

整条线已经积累固定任务导航、有限旧命令保持和一次真实旧失例救回。T792 fixed batch 的 W′ 丢 1/2 旧任务，D′ 恢复到 2/2，两者新任务均 2/2。新批次 W/U/S/D 旧损失均为 0，W/U/D 新任务 2/2，S 为 1/2。全场地 W′ 与 D′ 都是 7/24，远档都是 0/8。跨批次的抗遗忘优势仍需验证。

[整线复盘](WHOLE_LINE_RETROSPECTIVE.md) · [最新四组结果](../day_20261201/t792/fresh_retention_batch/RESULTS.md) · [全场地结果](../night_20261201_1202/paired_panel/RESULTS.md)

## 归档范围

恢复目录覆盖本次盘点的 Stage runs 原件和此前清理清单中的原始路径，共 154,260 个路径，10,636,204,837 字节。Python 字节码缓存和锁文件排除。内容相同的路径共享一个对象。已有附件沿用历史完整下载和成员 SHA 回执，并核对远端当前大小与 SHA。新增对象在本轮上传后完整下载，解压逐成员核验。

恢复索引为 RESTORE_CATALOG.json.gz。paths 保存原路径对应的 SHA256 与大小，objects 将内容 SHA 映射到 receipt_paths 中的回执编号和归档成员路径。new_groups 固定本轮新包成员。新回执存于 packs，历史回执保留原路径。历史 partial 文件保留其原始状态，本次闭环结果另行记录。

[归档计划](ARCHIVE_PLAN.json) · [旧附件现状核对](REUSED_REMOTE_ASSETS_CHECK.json) · [首次本地释放清单](LOCAL_RELEASE_MANIFEST.json) · [GitHub Release](https://github.com/frank8763/winkun/releases/tag/stage-evidence-closeout-2026-12-02)

## 恢复原件

在仓库根目录运行以下命令，将需要的原件恢复到原路径。已有文件会核验 SHA，目标路径缺失时下载对应附件、验证压缩包及成员 SHA 后写入。可用 --destination 指定一个空目录进行恢复演练。运行依赖历史原件的实验前，需要先恢复其依赖文件。

```bash
/usr/bin/python3 stage/experiments/closeout_20261202/restore.py stage/runs/需要恢复的目录/原件文件
```

代码、论文入口和 SHA 回执通过 main 分支保存。大体积原始内容通过 Release 保存。恢复目录同时通过 Git 与 Release 发布。

恢复工具包 stage-recovery-kit-20261202.tar.zst 位于同一 Release，包含恢复目录、所有引用回执、工具源代码和清理清单。下载后在空目录解压即可使用；工具依赖 Python 3.11+、curl 和 zstd。工具包的完整读回回执另存 METADATA_REMOTE_RECEIPT.json。

## 清理后的机制研究

用户随后要求继续推进抗遗忘及记忆/探索决策树。早先的[机制与验证顺序](RETENTION_MEMORY_DECISION_PLAN.md)和[直接输入静态核验](RETENTION_NEXT_STATIC_CHECK.json)记录当时设计阶段。后续候选资格、部分闭环与完整备份已完成，见[实际结果](cfs_closed_loop/RESULTS.md)。F/S对照尚缺，C没有比同批原D′或F多保住旧任务的证据。

本次新增只读算术和资源冲突取证补丁，三项零物理回归检查通过，尚未接入新原生入口。[成本纠正](cfs_closed_loop/SYNC_COST_RECONCILIATION.json)保留原0.000837秒错误派生值；备份内部19.624秒，完整unit精确耗时缺证，可核区间19.624–86.022秒。既有原件备份的完整读回状态不变。
