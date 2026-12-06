# T886 固定旧根随机续行碰撞

原 T791 登记首个随机流 `[66920261120, 0]` 在同一冻结 T786 和旧训练根上，原窄布局 19,016 步安全到达，固定斜向布局 15,488 步碰撞、终距 1.4259 米。两布局实际初始积分、目标和原生时钟保持，重叠 155 个决策的随机创新量逐位一致。无改动权重、其它随机流或额外回合。该唯一采样未取得斜向旧训练根的安全续行。 [窄布局首流独审](../../day_20261201/t792/completion_003/startup_repair/seed0_evidence/isolated/SEED0_AUDIT.json) · [斜向固定协议](PROTOCOL.md)

本次一原生、15,488 步、4 调用，零超时、越界、缺测或优化器。冷审以相同采样算法重建因果命令和终局，零新物理。12 原件共 322,899 字节及恢复索引完整逐件远端读回，登记 PID 已退出。 [执行](EXECUTION.json) · [退出](EXIT_IDENTITIES.json) · [备份](BACKUP_READBACK_RECEIPT.json)

短根在斜向布局仍有经审的名义安全训练记录。旧根的名义及本次预锁随机续行均碰撞，原两纠偏家族继续缺资格。保留所有原件及缺测，停止该固定旧根的追加采样。 [T884 两根名义资格](../t884_off_axis_t786_training_nominal/FINDINGS.md) · [T885 读数与局限](../t885_off_axis_training_trace_audit_recovery/FINDINGS.md)
