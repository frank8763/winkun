# T786 静态训练采样对照结果

本轮从冻结 T786 after_batch_4 策略起点出发，普通采样和开阔／墙端重点采样各运行两批，每批四个训练槽，每槽 20,000 原生物理步。两组各 160,000 步，均完成独审，未发生动态块启动。两组均使用普通 PPO 更新适配层和价值网络，本实验没有估计安全乘子。此前普通 PPO／安全 PPO 小试的两个安全乘子为零。

## 结论

- 重点采样相对冻结 T786 没有新增安全到达，静态门 `gained=[]`，因此按预注册协议不启动动态全场 24 项。
- 普通组 24/24 项终局与冻结 T786 一致，共 7 到达、10 碰撞、7 超时。重点组为 6 到达、10 碰撞、8 超时，唯一变化是 5.204 米扇区 5 第一项由到达变为超时。
- 开阔慢进窗口共 98 个。冻结 T786 的 98 个窗口均未达到 7.4 cm/s 持续推进门槛。普通组 3/97 个可比窗口达到，重点组 2/98 个达到。普通组有 1 个窗口净空发生变化，按协议记为 `visibility_changed`，没有补零。
- 重点组墙端训练没有带来静态墙端终局改善。墙端训练根在训练预算内均为截断，固定面板墙端碰撞终局没有减少。

## 固定面板终局

分组数字按“安全到达／碰撞／超时／越界”排列。

| 距离 | 冻结 T786 | 普通采样 | 重点采样 |
|---|---:|---:|---:|
| 5.204 米 | 5／0／3／0 | 5／0／3／0 | 4／0／4／0 |
| 9.617 米 | 2／4／2／0 | 2／4／2／0 | 2／4／2／0 |
| 12.565 米 | 0／6／2／0 | 0／6／2／0 | 0／6／2／0 |

全表逐项对比如下。

| 扇区 | 任务 | 冻结 T786 | 普通采样 | 重点采样 | 重点墙端接触归类 |
|---|---|---|---|---|---|
| sector0 | t502_field_sector0_offset1 | 超时 | 超时 | 超时 | 无 |
| sector0 | t502_field_sector0_offset2 | 超时 | 超时 | 超时 | 无 |
| sector0 | t502_field_sector0_offset3 | 碰撞 | 碰撞 | 碰撞 | 无 |
| sector1 | t502_field_sector1_offset1 | 超时 | 超时 | 超时 | 无 |
| sector1 | t502_field_sector1_offset2 | 碰撞 | 碰撞 | 碰撞 | real_rect_obs_0 |
| sector1 | t502_field_sector1_offset3 | 碰撞 | 碰撞 | 碰撞 | 无 |
| sector2 | t502_field_sector2_offset1 | 到达 | 到达 | 到达 | 无 |
| sector2 | t502_field_sector2_offset2 | 碰撞 | 碰撞 | 碰撞 | 无 |
| sector2 | t502_field_sector2_offset3 | 超时 | 超时 | 超时 | 无 |
| sector3 | t502_field_sector3_offset1 | 到达 | 到达 | 到达 | 无 |
| sector3 | t502_field_sector3_offset2 | 到达 | 到达 | 到达 | 无 |
| sector3 | t502_field_sector3_offset3 | 碰撞 | 碰撞 | 碰撞 | real_rect_obs_6 |
| sector4 | t502_field_sector4_offset1 | 到达 | 到达 | 到达 | 无 |
| sector4 | t502_field_sector4_offset2 | 碰撞 | 碰撞 | 碰撞 | 无 |
| sector4 | t502_field_sector4_offset3 | 超时 | 超时 | 超时 | 无 |
| sector5 | t502_field_sector5_offset1 | 到达 | 到达 | 超时 | 无 |
| sector5 | t502_field_sector5_offset2 | 到达 | 到达 | 到达 | 无 |
| sector5 | t502_field_sector5_offset3 | 碰撞 | 碰撞 | 碰撞 | real_rect_obs_8 |
| sector6 | t502_field_sector6_offset1 | 到达 | 到达 | 到达 | 无 |
| sector6 | t502_field_sector6_offset2 | 碰撞 | 碰撞 | 碰撞 | real_rect_obs_7 |
| sector6 | t502_field_sector6_offset3 | 碰撞 | 碰撞 | 碰撞 | 无 |
| sector7 | t502_field_sector7_offset1 | 超时 | 超时 | 超时 | 无 |
| sector7 | t502_field_sector7_offset2 | 超时 | 超时 | 超时 | 无 |
| sector7 | t502_field_sector7_offset3 | 碰撞 | 碰撞 | 碰撞 | real_rect_obs_7 |

## 训练与审计

| 块 | 原生步数 | Actor 更新 | Value 更新 | 独审 | 本地读回 |
|---|---:|---:|---:|---|---|
| 普通第 1 批 | 80,000 | 4 | 16 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_ordinary_b1/AUDIT.json) | [73 件](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_ordinary_b1/LOCAL_READBACK.json) |
| 普通第 2 批 | 80,000 | 4 | 16 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_ordinary_b2/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_ordinary_b2/LOCAL_READBACK.json) |
| 重点第 1 批 | 80,000 | 4 | 16 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_focused_b1/AUDIT.json) | [61 件](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_focused_b1/LOCAL_READBACK.json) |
| 重点第 2 批 | 80,000 | 4 | 16 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_focused_b2/AUDIT.json) | [56 件](../../../runs/t817_direction_control/memory_weighted_fork/static_sampling_t786_focused_b2/LOCAL_READBACK.json) |

固定验收 8 批共 48 条冻结模型回合，每个任务由普通和重点模型各跑一次。两组各 24 项均完成独审和本地 SHA-256 读回。每个验收批次为 6 条回合，原生步数及读回收据见 [汇总审计](../../../runs/t817_direction_control/static_sampling_t786_report/CHECKED_SUMMARY.json)。

## 开阔段和墙端复核

开阔窗口的速度统计使用同一 5 秒窗口、同一雷达可见性条件和同一 7.4 cm/s 门槛。三方共同可比窗口为 97 个。平均净接近速度分别为冻结 T786 0.913、普通采样 0.934、重点采样 0.920 cm/s，均远低于持续推进门槛。

墙端接触位置采用保存的最终积分状态做零物理步 `mj_setState(..., mjSTATE_INTEGRATION)` 与 `mj_forward` 重算。普通和重点模型的 20 个碰撞终局与原生接触名称及墙端归类逐项一致。冻结 T786 原档保留原生接触名单，新增端点位置重算记录在 [WALL_CONTACTS.json](../../../runs/t817_direction_control/static_sampling_t786_report/WALL_CONTACTS.json)。

![静态采样对照图](../../../runs/t817_direction_control/static_sampling_t786_report/STATIC_COMPARISON.png)

图和机器可读汇总见 [CHECKED_SUMMARY.json](../../../runs/t817_direction_control/static_sampling_t786_report/CHECKED_SUMMARY.json)。动态阶段没有启动，故本轮没有新的动态到达或障碍暴露结果。
