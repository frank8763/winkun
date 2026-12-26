# 冻结末段转向副本在两根闭环均超时

使用同一个已重载核验的固定副本，sector7 原窄布局及独立东北绕侧墙各运行一次。整体 **2 次原生、104,112 物理步、6 次计费调用**。完整终局为 **2 超时、0 到达、0 碰撞、0 越界、0 缺测**，零新增优化器。 [有限步结果](../steering_shadow/FINDINGS.md) · [闭环合同](PROTOCOL.md)

| 固定任务 | 已归档冻结原策略 | 转向副本 |
|---|---|---|
| sector7 拟合来源 | T786 超时，64,112 步，终距 3.056 米 | 超时，64,112 步，终距 3.052 米 |
| 东北绕侧墙独立训练根 | T501、T786 均超时，40,000 步 | 超时，40,000 步，终距 2.391 米 |

实际转向的小幅改变未使两任务取得安全到达。当前固定副本收尾，另一独立训练家族的终局差异仍缺。此比较沿用各自的重置、场景及原时钟。 [原 sector7 控制](../../t865_narrow_training_root_reference/FINDINGS.md) · [原东北控制](../reverse_qualification/FINDINGS.md)

原主角色完成两趟原生并写出两个档案后，汇总漏传固定分叉字段，原冷审未启动。只读恢复补传决策 0，以两套冷进程逐命令重建及复核终局，结论一致。恢复零物理、原生和优化器，原运行和错误原件保留。两块合计 27 件原件、493,578 字节与两个恢复索引完成远端逐成员核验。两服务及全部登记 PID/startticks 已退出。 [原执行](EXECUTION.json) · [原件核验](BACKUP_READBACK_RECEIPT.json) · [审计恢复](../steering_shadow_native_audit_recovery/EXECUTION.json) · [恢复读回](../steering_shadow_native_audit_recovery/BACKUP_READBACK_RECEIPT.json) · [后续来源准备](NEXT.md)
