# T892 侧向接近风险与静动态全场对照

保留 T891 的驱动，按最近一秒的左右最短量距预测相对接近，在同一循环策略中改变转向。量距变化可能来自车辆自运动，也可能来自移动柱，未用障碍物真值。

各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。

| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | T891 | 8／0／0 | 8／0／0 | 5／3／0 | 21/24 | 87.5% | 0／0 |
| 静态 | T892 | 8／0／0 | 8／0／0 | 3／4／1 | 19/24 | 79.2% | 0／0 |
| 动态 | T891 | 8／0／0 | 8／0／0 | 3／5／0 | 19/24 | 79.2% | 0／0 |
| 动态 | T892 | 8／0／0 | 8／0／0 | 3／4／1 | 19/24 | 79.2% | 0／0 |

**预定门槛未通过。** 要求两环境分别保留父策略全部原成功、碰撞不增、至少新增一项长距到达，无越界及缺测。

![逐项核对](../../../runs/t817_direction_control/t892_temporal_report/PANEL.png)

## 逐项变化与移动柱暴露

- 静态保留 19/21，新增 无，丢失 12.565 米扇区 0、2。碰撞从 3 次变为 4 次。
- 动态保留 18/19，新增 12.565 米扇区 3，丢失 12.565 米扇区 0。碰撞从 5 次变为 4 次。

动态 18/24 项的决策雷达扫到移动柱，其中 14 项安全到达。直接接触移动柱 1 次。

## 长距各扇区

| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |
|---:|---|---|---:|---:|---:|---|
| 0 | 碰撞 · 圆柱 2 | 碰撞 · 圆柱 2 | 105.720／105.394 | 3.478／3.489 | 129 | 否 |
| 1 | 到达 | 到达 | 98.360／98.364 | 0.200／0.200 | 67 | 否 |
| 2 | 超时 | 碰撞 · 圆柱 8 | 167.532／103.828 | 2.443／2.821 | 292 | 否 |
| 3 | 到达 | 到达 | 102.474／104.546 | 0.200／0.200 | 252 | 否 |
| 4 | 碰撞 · 矩形 9 | 超时 | 118.942／167.532 | 3.753／1.530 | 113 | 否 |
| 5 | 到达 | 到达 | 123.058／123.208 | 0.200／0.200 | 206 | 否 |
| 6 | 碰撞 · 矩形 9 | 碰撞 · 矩形 9 | 47.358／45.050 | 7.719／7.713 | 208 | 否 |
| 7 | 碰撞 · 矩形 7 | 碰撞 · 矩形 7 | 3.228／3.228 | 12.308／12.308 | 0 | 是 |

![长距原生轨迹](../../../runs/t817_direction_control/t892_temporal_report/LONG_ROUTES.png)

## 机制与边界

- 长距扇区 2 静动首次动作分歧在第 18600 步，共同运行时最大位置差 0.214 米。动态碰撞 · 圆柱 8，用时 103.828 秒，车体参考点与移动柱中心最小间距 0.641 米。
- 长距扇区 3 静动首次动作分歧在第 13500 步，共同运行时最大位置差 0.356 米。动态到达，用时 104.546 秒，车体参考点与移动柱中心最小间距 0.814 米。
- 长距扇区 4 静动首次动作分歧在第 29400 步，共同运行时最大位置差 0.117 米。动态超时，用时 167.532 秒，车体参考点与移动柱中心最小间距 1.900 米。
- 长距扇区 6 静动首次动作分歧在第 100 步，共同运行时最大位置差 0.346 米。动态碰撞 · 矩形 9，用时 45.050 秒，车体参考点与移动柱中心最小间距 0.945 米。
- 长距扇区 7 静动逐步位姿与终止标志相同。动态碰撞 · 矩形 7，用时 3.228 秒，车体参考点与移动柱中心最小间距 4.265 米。

中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。

本轮 1,629,462／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。

[协议](T892_TEMPORAL_PROTOCOL.md) · [固定输入](T892_TEMPORAL_DESIGN.json) · [逐项结果](../../../runs/t817_direction_control/t892_temporal_report/CHECKED_RESULTS.json) · [本地索引](../../../runs/t817_direction_control/t892_temporal_report/LOCAL_READBACK.json) · [阶段计划](T892_ONWARD.md)

| 批次 | 物理步 | 独审 | 逐件读回 |
|---|---:|---|---|
| t892_temporal_panel_00 | 162,531 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_00/LOCAL_READBACK.json) |
| t892_temporal_panel_01 | 109,231 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_01/LOCAL_READBACK.json) |
| t892_temporal_panel_02 | 210,174 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_02/LOCAL_READBACK.json) |
| t892_temporal_panel_03 | 217,856 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_03/LOCAL_READBACK.json) |
| t892_temporal_panel_04 | 191,888 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_04/LOCAL_READBACK.json) |
| t892_temporal_panel_05 | 179,938 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_05/LOCAL_READBACK.json) |
| t892_temporal_panel_06 | 211,418 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_06/LOCAL_READBACK.json) |
| t892_temporal_panel_07 | 346,426 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t892_temporal_panel_07/LOCAL_READBACK.json) |
