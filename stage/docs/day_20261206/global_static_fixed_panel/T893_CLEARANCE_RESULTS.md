# T893 前轮横向包络与近场转向

T892 未能保留原成功。本次以 T891 为父策略，使用前轮横向外缘上界和近场雷达投影改变转向。前轮的静态占据范围不能代表整车的运动净空。

各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。

| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | T891 | 8／0／0 | 8／0／0 | 5／3／0 | 21/24 | 87.5% | 0／0 |
| 静态 | T893 | 8／0／0 | 8／0／0 | 5／3／0 | 21/24 | 87.5% | 0／0 |
| 动态 | T891 | 8／0／0 | 8／0／0 | 3／5／0 | 19/24 | 79.2% | 0／0 |
| 动态 | T893 | 8／0／0 | 8／0／0 | 4／4／0 | 20/24 | 83.3% | 0／0 |

**预定门槛通过。** 要求两环境分别保留父策略全部原成功、碰撞不增、至少新增一项长距到达，无越界及缺测。

![逐项核对](../../../runs/t817_direction_control/t893_clearance_report/PANEL.png)

## 逐项变化与移动柱暴露

- 静态保留 21/21，新增 无，丢失 无。碰撞从 3 次变为 3 次。
- 动态保留 19/19，新增 12.565 米扇区 3，丢失 无。碰撞从 5 次变为 4 次。

动态 17/24 项的决策雷达扫到移动柱，其中 14 项安全到达。直接接触移动柱 1 次。

## 长距各扇区

| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |
|---:|---|---|---:|---:|---:|---|
| 0 | 到达 | 到达 | 118.096／118.034 | 0.200／0.200 | 125 | 否 |
| 1 | 到达 | 到达 | 95.848／95.852 | 0.200／0.200 | 68 | 否 |
| 2 | 到达 | 碰撞 · 圆柱 8 | 110.820／91.820 | 0.200／2.715 | 259 | 否 |
| 3 | 到达 | 到达 | 106.820／107.936 | 0.200／0.200 | 254 | 否 |
| 4 | 碰撞 · 矩形 9 | 碰撞 · 矩形 9 | 88.626／88.526 | 4.384／4.386 | 77 | 否 |
| 5 | 到达 | 到达 | 121.092／120.882 | 0.200／0.200 | 208 | 否 |
| 6 | 碰撞 · 矩形 9 | 碰撞 · 矩形 9 | 45.166／44.100 | 7.719／7.723 | 213 | 否 |
| 7 | 碰撞 · 矩形 7 | 碰撞 · 矩形 7 | 3.132／3.132 | 12.306／12.306 | 0 | 是 |

![长距原生轨迹](../../../runs/t817_direction_control/t893_clearance_report/LONG_ROUTES.png)

## 机制与边界

- 长距扇区 2 静动首次动作分歧在第 18400 步，共同运行时最大位置差 0.538 米。动态碰撞 · 圆柱 8，用时 91.820 秒，车体参考点与移动柱中心最小间距 0.641 米。
- 长距扇区 3 静动首次动作分歧在第 15400 步，共同运行时最大位置差 0.209 米。动态到达，用时 107.936 秒，车体参考点与移动柱中心最小间距 0.747 米。
- 长距扇区 4 静动首次动作分歧在第 28100 步，共同运行时最大位置差 0.007 米。动态碰撞 · 矩形 9，用时 88.526 秒，车体参考点与移动柱中心最小间距 1.772 米。
- 长距扇区 6 静动首次动作分歧在第 100 步，共同运行时最大位置差 0.218 米。动态碰撞 · 矩形 9，用时 44.100 秒，车体参考点与移动柱中心最小间距 0.905 米。
- 长距扇区 7 静动逐步位姿与终止标志相同。动态碰撞 · 矩形 7，用时 3.132 秒，车体参考点与移动柱中心最小间距 4.265 米。

中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。

本轮 1,551,612／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。

[协议](T893_CLEARANCE_PROTOCOL.md) · [固定输入](T893_CLEARANCE_DESIGN.json) · [逐项结果](../../../runs/t817_direction_control/t893_clearance_report/CHECKED_RESULTS.json) · [本地索引](../../../runs/t817_direction_control/t893_clearance_report/LOCAL_READBACK.json) · [阶段计划](T892_ONWARD.md)

| 批次 | 物理步 | 独审 | 逐件读回 |
|---|---:|---|---|
| t893_clearance_panel_00 | 160,289 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_00/LOCAL_READBACK.json) |
| t893_clearance_panel_01 | 107,562 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_01/LOCAL_READBACK.json) |
| t893_clearance_panel_02 | 200,513 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_02/LOCAL_READBACK.json) |
| t893_clearance_panel_03 | 230,014 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_03/LOCAL_READBACK.json) |
| t893_clearance_panel_04 | 195,756 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_04/LOCAL_READBACK.json) |
| t893_clearance_panel_05 | 186,699 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_05/LOCAL_READBACK.json) |
| t893_clearance_panel_06 | 207,107 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_06/LOCAL_READBACK.json) |
| t893_clearance_panel_07 | 263,672 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t893_clearance_panel_07/LOCAL_READBACK.json) |
