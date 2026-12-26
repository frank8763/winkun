# 东侧外带原生零步缺失主算恢复

保留原冷审 CPU15 的完整结果、原积分和 120 维首包。CPU14 只补原主算失败在初始化前缺失的那一次零步。冻结原场景、重置、种子、目标、时钟、局部观测及唯一执行出口。恢复只把初始化意图文件写入已登记的主算绝对路径。主算须与冷审完整结果和 ZERO_STEP 原件逐字节相同，13 门均通过，才取得配对零步资格。原冷审不再初始化。 [原协议](../east_outer_northbound_opposed_box_then_post_zero_step/PROTOCOL.md) · [原错误与冷审](../east_outer_northbound_opposed_box_then_post_zero_step/FINDINGS.md) · [原件读回](../east_outer_northbound_opposed_box_then_post_zero_step/BACKUP_READBACK_RECEIPT.json)

前一轮错误发生在冻结工厂改变工作目录后。复核 CPython 工作目录与绝对路径行为，核验新意图记录使用独享主算路径。保留原 MuJoCo 零步积分及碰撞树口径。 [Python 工作目录](https://docs.python.org/3.10/library/os.html#os.chdir) · [Python 路径](https://docs.python.org/3.10/library/pathlib.html#pathlib.PurePath.is_absolute) · [MuJoCo 状态复现](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility)

主算绑定 CPU14，单逻辑线程、单线程、CPU-only、独享目录。连续 30 秒含 SMT 隔离才准入，准入上限 120 秒，主算与原件比对上限 85 秒，科学总限 240 秒。重叠期间暂停本块计算，在原截止内无法恢复即收尾。新增初始化限一次，合计原生初始化最多两次。原生回合、物理步、模型前向、采样、训练和验收均限零。8 GiB、零 Swap，空盘大于 40 GiB，runs 9.95 GiB 内保留 128 MiB。原块与恢复块共用 2 MiB 原件额度，扣除已归档 52,943 字节，剩余 2,044,209 字节，单件 192 KiB。备份准入 40 秒，原件和索引逐成员读回限 150 秒。任何门未过即保存失败。完成备份读回后另立两冻结端点合同。
