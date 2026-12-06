# T884 两训练根仅短目标取得斜向场景安全续行

同一冻结 T786 在固定斜向布局从零 carry 确定性运行两训练根，实际场景、首观测、积分、目标和时钟通过 T883 合同。各一次完整原生记录，总 26,874 物理步、6 计费调用，零优化器、越界、超时或缺测。 [登记](PROTOCOL.md) · [重置身份](../t883_off_axis_replay_roots_identity/FINDINGS.md)

| 训练根 | 原窄布局 | 固定斜向布局 |
|---|---|---|
| dev_task6_20 | 18,667 步安全到达 | 13,719 步碰撞，终距 1.4463 米 |
| t834_training_prefix_3 | 13,155 步安全到达 | 13,155 步安全到达 |

两根名义终局资格未齐备，原预声明两家族分叉没有登记。短根只取得场景内一条安全训练续行。旧任务验收未使用。斜向的学习前旧安全缺口仍由 T882 独立记录。 [旧根原控制](../t847_t786_old_training_nominal/FINDINGS.md) · [短根原控制](../t837_deterministic_donor_goal/FINDINGS.md) · [T882 旧验收](../t882_off_axis_parent_old_baseline_recovery/FINDINGS.md)

主算曾因核重叠暂停，重新取得连续隔离后完成。冷审逐项重建记录核验，无额外物理。13 件原件共 438,963 字节及恢复索引完整远端读回，登记 PID 退出。下一 T885 只核保存的四条训练记录，对照首次闭环分离和短根全轨迹相等性。 [执行](EXECUTION.json) · [备份](BACKUP_READBACK_RECEIPT.json) · [下一只读比较](../t885_off_axis_training_trace_comparison/PROTOCOL.md)
