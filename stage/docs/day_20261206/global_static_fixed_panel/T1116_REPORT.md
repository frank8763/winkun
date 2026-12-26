# T1116 训练前污染审计结果

只读核对 T1098 原始预检 manifest 与 T1109–T1111 三批固定反事实。没有修改任何训练、校准、开发或留出分区。

- 既有 T1098 规范行 4,437 条
- 三批固定反事实决策行 6,792 条
- 三批内部固定查询别名 766 条，去重后 5,546 个键
- 与既有训练行观测哈希重合 0
- 与既有布局族重合 0
- 与既有动作哈希重合 0
- 参数更新、优化器步和 Actor 更新均为 0

766 条别名来自相同冻结查询在 T1109–T1111 的重复对照，不能计作独立训练样本。既有 T1098 manifest 未被写回，训练数据不变。该审计只证明没有把固定反事实写进既有分区，不代表 Q、风险头或 Actor 门槛通过。

- [协议](T1116_CONTAMINATION_PROTOCOL.md)
- [结果](../../../runs/t817_direction_control/t1116_contamination_audit_v4/RESULT.json)
- [独立复算](../../../runs/t817_direction_control/t1116_contamination_audit_v4/INDEPENDENT.json)
- [本地读回](../../../runs/t817_direction_control/t1116_contamination_audit_v4/LOCAL_READBACK.json)
- [SHA-256](../../../runs/t817_direction_control/t1116_contamination_audit_v4/SHA256.txt)
