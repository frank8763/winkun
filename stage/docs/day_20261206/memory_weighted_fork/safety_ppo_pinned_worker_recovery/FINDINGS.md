# 静态普通 PPO 与安全 PPO 配对小试

2026-12-12。两个策略从同一冻结 T786 开始，两批各训练四回合，随后分别进行十项固定验收。全部 36 次尝试完成，合计 531,820／1,249,092 物理步。CPU 物理核重叠时暂停 Stage 两次，取得隔离后按原进度续行。冷审重建了 16 个 Actor 更新与 64 个 Value 更新。350 件原件、60,863,037 字节本地逐件 SHA-256 读回。[原始独审结果](../../../../runs/t817_direction_control/memory_weighted_fork/safety_ppo_pinned_worker_recovery/RESULT.json) · [本地读回](../../../../runs/t817_direction_control/memory_weighted_fork/safety_ppo_pinned_worker_recovery/LOCAL_READBACK.json)

| 策略 | 训练到达／碰撞 | 固定验收到达／碰撞／超时 | 缺测 |
|---|---|---|---|
| 普通 PPO | 7／1 | 5／5／0 | 0 |
| 安全 PPO | 7／1 | 5／5／0 | 0 |

两臂的十项逐项终局相同，两项保留场景都到达。安全约束门槛要求至少少两次碰撞，本次差异为零。两批训练碰撞率各为 0.25 和 0，安全乘子始终为 0，两臂末策略哈希完全相同。该小试因此没有观察到非零乘子下的策略差异。固定面板无新策略晋级，动态验证沿用原冻结 T786。[配对协议](../SAFETY_PPO_PAIRED_PILOT_PREREG_DRAFT.md) · [动态接续](../../global_static_fixed_panel/OVERNIGHT_STATIC_TO_DYNAMIC.md)

远端归档请求反复收到 HTTP 422，达到既定时限后退出。本地逐件读回通过，远端读回待补。[传输回执](TRANSPORT_RETRIES.jsonl)
