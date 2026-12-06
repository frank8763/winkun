# T882 在零角色时因资源隔离缺测

登记服务在 CPU14 的 150 秒等待内未取得物理核含 SMT 连续 30 秒隔离，按原条件退出。主算与冷审均未启动，两项原生回合与所有零步检查均未执行，两个终局缺测。科学预算未消费。现场服务与 supervisor 的 PID/startticks 已核退出；唯一运行原件及恢复索引已完整远端读回。 [运行](EXECUTION.json) · [退出](EXIT_IDENTITIES.json) · [备份](BACKUP_READBACK_RECEIPT.json)

只保留一次同登记两项的资源恢复机会。先另外观察到 CPU14 物理核连续 30 秒隔离，再登记并在新入口重新验证隔离。原场景、父策略、任务次序和科学上限以原合同为准。 [恢复准备](../t882_off_axis_parent_old_baseline_recovery/PROTOCOL.md)
