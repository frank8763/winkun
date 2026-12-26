# 已存扰动续行的场景字段读取修复

原入口将 32 字节的 `scene_sha256` 当成标量，主算在首条记录的场景检查处退出，主算结果和独审缺测。原入口、退出日志和备份保留。唯一恢复将该字节串编码为十六进制后与已审场景哈希比较，继续以原四个训练档案、原自主区间、原阈值、原统计方法和原停止条件执行。没有新模拟器初始化、原生回合、物理步、模型前向或更新。 [原合同](../perturbed_right_turn_support/PROTOCOL.md) · [原执行](../perturbed_right_turn_support/EXECUTION.json) · [原备份](../perturbed_right_turn_support/BACKUP_READBACK_RECEIPT.json)

原入口只读到首记录的检查点，未形成科学读数。恢复须重新通过同一 CPU14 单线程 CPU-only、含 SMT 的连续 30 秒隔离、8 GiB 与零 Swap。独立锁定初等 120 秒、主审各 80 秒、科学外层 470 秒、备份读回 130 秒、新原件 1 MiB、单件 128 KiB。主审完成逐项比对后归档。若再失败，保留缺测并收尾本来源。
