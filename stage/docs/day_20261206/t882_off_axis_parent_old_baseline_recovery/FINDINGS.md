# T882 斜向场景学习前两旧基线未过

两项均采用同一冻结 T501、对应原积分和目标、23,334 步原上限。斜向布局的首观测与 T881 一致，两个零步检查通过。两次真正执行都因原生接触条件终止，无安全到达、超时、越界或缺测。 [斜向身份](../t881_off_axis_scene_identity_recovery/FINDINGS.md) · [登记](AUTHORIZATION.json)

| 固定旧项 | 原窄布局 T501 | +0.60 米加宽 T501 | 斜向布局 T501 |
|---|---|---|---|
| dev_task6_21 | 安全到达 | 23,334 步超时，终距 0.4436 米 | 14,685 步碰撞，终距 1.4486 米 |
| hold_task6_06 | 安全到达 | 23,334 步超时，终距 0.4548 米 | 14,605 步碰撞，终距 1.3207 米 |

三布局用的是同一学习前 Actor。固定的斜向变化改变了两项旧任务的成败。该结果限定在这两条配对重置，实际碰撞对象未知。两旧同布局学习前资格未过，学习后原生对子未登记。在原窄布局得到的联合恢复结论仍按原布局口径报告。 [窄布局来源](../t845_t786_baseline_provenance/FINDINGS.md) · [加宽基线](../t870_wide_parent_old_baseline/FINDINGS.md) · [原联合恢复](../t858_frozen_response_panel/FINDINGS.md)

首次未取得连续隔离而未启动任何角色，零科学消耗。唯一资源恢复新增 2 原生、29,290 物理步、6 调用、零优化器。冷审逐项重建确定性签名和原件核验，未追加物理。13 原件共 472,064 字节及恢复索引完整远端读回，登记 PID 与服务已退出。 [首入口与归档](../t882_off_axis_parent_old_baseline/FINDINGS.md) · [本次执行](EXECUTION.json) · [备份](BACKUP_READBACK_RECEIPT.json) · [退出](EXIT_IDENTITIES.json)
