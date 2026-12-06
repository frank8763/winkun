# T885 唯一只读冷审恢复

原 T885 主算完整，第一次冷审核重叠暂停并重新取得隔离，至该角色原外层截止前未写出审计结果。保留主算、冷审缺测、启动与退出记录及原归档。只启动一个新冷审角色，读取原锁定的四条训练记录，逐项与主算比较。零新增主算、模型、原生、物理或优化器，不改数据、几何和算法。 [原比较](../t885_off_axis_training_trace_comparison/PROTOCOL.md) · [原执行](../t885_off_axis_training_trace_comparison/EXECUTION.json) · [原备份](../t885_off_axis_training_trace_comparison/BACKUP_READBACK_RECEIPT.json)

冷审主动工作上限 105 秒，另有角色前 30 秒隔离，初始等待上限 150 秒，科学外层 370 秒，完整备份和索引读回 120 秒。新原件 1 MiB，单原件 256 KiB。CPU14 单线程 CPU-only、物理核含 SMT 连续隔离 30 秒、8 GiB、零 Swap、原磁盘门槛。若冷审仍缺测，原比较保留未独审状态。
