# 冻结训练来源核账的唯一读取恢复

首入口读取 T884 旧训练根的历史合同，逐项 `mode` 字段缺失而退出。T884 登记、原生采集和冷审通过 `t860` 的默认调用，`autonomous_margin_panel.collect` 未收到 `policy_seed` 时固定关闭采样。恢复仅对这一个已审条目补足内存中的模式标签，核对其它条目及全部哈希时沿用原协议。初次准入预检发现原绝对截止前余时低于监督器要求，首入口已经独立归档。本恢复采用单独的只读维修预算。 [原执行](../frozen_donor_source_reconcile/EXECUTION.json) · [原备份](../frozen_donor_source_reconcile/BACKUP_READBACK_RECEIPT.json) · [T884 预注册](../../t884_off_axis_t786_training_nominal/PROTOCOL.md)

主审各最多 55 秒，初等最多 95 秒，科学外层 330 秒，备份读回 110 秒。另留 1 MiB 容量，两个块全量合计低于原 2 MiB。CPU14 单线程、CPU-only、整核连续隔离 30 秒、8 GiB 零 Swap。零初始化、原生、物理、前向、采样、更新和验收。再次失败按本界限收尾。
