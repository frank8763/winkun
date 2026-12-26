# 八处冻结训练来源的确定性安全臂均已有 T501 对照

12 条已审记录中，9 条为确定性控制，3 条为固定采样。确定性安全到达有三条，分别为窄和斜向两布局的同一短目标及窄布局旧训练根。两份短目标记录均按 T786 原件 SHA256 对到各自的 T501 安全到达，旧根由 T792 复核确认两名义分支均到达。八处档案中可补 T501 缺臂的确定性安全记录为零。 [窄布局配对](../short_goal_control/FINDINGS.md) · [斜向配对](../off_axis_short_goal_endpoint/FINDINGS.md) · [旧根名义配对](../t792_archive_qualification_recovery/FINDINGS.md)

其余确定性记录为五条超时和一条碰撞，超时中一条同时越界。固定采样有两条安全到达和一条碰撞。T864／T866 两个加宽训练重置使用同一目标，两条加宽随机安全轨迹保留固定采样条件。当前汇总仍是 18 个完整场景配对、16 个训练谱系，其中一个确定性异终局家族，合格同前缀终局配对为零。 [加宽名义记录](../../t864_wide_training_root_qualification/FINDINGS.md) · [加宽采样](../../t866_wide_matched_sampling_support/FINDINGS.md) · [总表续项](../south_rect_rear_lineage/NEXT.md)

首入口因漏处理 T884 旧根缺失的 `mode` 字段退出。唯一读取恢复按原采集调用定义补足该条标签，主审从各自的已审 JSON 终局及备份索引重建相同的表。冷审重取 30.181 秒连续隔离后完成。两块分别有 8／12 件原件，28,118／48,511 字节及各自索引完成逐成员远端读回，登记身份均已退出。零新增原生、初始化、物理、模型前向、采样和更新。 [首入口归档](../frozen_donor_source_reconcile/BACKUP_READBACK_RECEIPT.json) · [恢复执行](EXECUTION.json) · [恢复读回](BACKUP_READBACK_RECEIPT.json) · [下一训练来源](NEXT.md)
