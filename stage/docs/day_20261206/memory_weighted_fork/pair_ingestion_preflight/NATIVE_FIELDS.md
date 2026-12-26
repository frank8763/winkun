# 原生入库字段草案

原阶段 1 已保存因果观测、实际命令、逐持有摘要、分叉积分和终局字段。此表只根据 Stage 执行源码确定接线位置。原生核验需要另行登记明确的训练家族、原件和独审收据。 [原生记录入口](../../../../experiments/t817_direction_control/memory_weighted_fork.py#L194) · [原端点冷审](../../../../experiments/t817_direction_control/memory_weighted_endpoint_qualification.py#L96)

| 入库用途 | 现有来源及核验 |
|---|---|
| 训练身份 | 用登记表绑定父重置、目标谱系及拆分，再核 `scene`、`initial_native_integration`、首个 `states` 及 `goal`。独立核对目标谱系和家族角色。 |
| 完整共同历史 | 分叉前逐位核对 `hold_hash`、`states`、`actions`、`native_counts`。在分叉索引核对当前 `states` 和完整 `fork_integration`。 |
| 循环状态 | 从空状态按共同前缀重算共享骨干的循环状态，记录分叉决策读入当前观测之前的状态摘要。冷审按原策略的逐步接口核对。 |
| 查询输入 | 取分叉前最近八条已执行 `states` 和 `actions`，再取分叉当前 `states`。每行观测第 117 至 118 列逐位对应上一条实际命令。命令差由两臂分叉时的真实 `actions` 核验。 |
| 安全终局与时钟 | 每条闭环轨迹使用末行 `end_flags` 和全程 `max_xy`，同时核 `native_counts` 之和与登记时钟。部分记录用实际已耗步、最后完整持有和中断原因入账。 |

现有两个整回合端点可以在决策 0 就分离。它们支持家族资格，却没有分叉前八个实际决策可用来构造本次合成格式的查询。后续局部分叉须在登记时锁定有足够共同历史的决策点，并从原生闭环确认两臂终局。越界到达可用于安全判据校验，达到阶段家族门仍须按原合同核对安全到达和未到达。 [整回合证据](../endpoint_qualification/FINDINGS.md) · [后续阶段门](../reverse_qualification/NEXT.md)
