# T895 远距宽侧转向记忆

冻结 T893 的驱动和循环主干，用初始左右雷达宽度差和底盘尺度提前改变远距转向，近障或接近目标时回到父读出。

各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。

| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | T893 | 8／0／0 | 8／0／0 | 5／3／0 | 21/24 | 87.5% | 0／0 |
| 静态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 动态 | T893 | 8／0／0 | 8／0／0 | 4／4／0 | 20/24 | 83.3% | 0／0 |
| 动态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |

**预定门槛通过。** 要求两环境分别保留父策略全部原成功、碰撞不增、至少新增一项长距到达，无越界及缺测。

![逐项核对](../../../runs/t817_direction_control/t895_open_side_report/PANEL.png)

## 逐项变化与移动柱暴露

- 静态保留 21/21，新增 12.565 米扇区 4、6，丢失 无。碰撞从 3 次变为 1 次。
- 动态保留 20/20，新增 12.565 米扇区 2、4、6，丢失 无。碰撞从 4 次变为 1 次。

长距扇区 4、6 静动全部到达目标达成。两种环境各至少 23/24 目标达成。

32 条短中距轨迹的感知包、实际动作和逐步物理记录均与父策略一致。

动态 16/24 项的决策雷达扫到移动柱，其中 16 项安全到达。直接接触移动柱 0 次。

## 长距各扇区

| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |
|---:|---|---|---:|---:|---:|---|
| 0 | 到达 | 到达 | 100.140／100.140 | 0.200／0.200 | 0 | 是 |
| 1 | 到达 | 到达 | 100.908／100.918 | 0.200／0.200 | 68 | 否 |
| 2 | 到达 | 到达 | 102.598／103.660 | 0.200／0.200 | 200 | 否 |
| 3 | 到达 | 到达 | 106.096／104.062 | 0.200／0.200 | 252 | 否 |
| 4 | 到达 | 到达 | 107.946／108.200 | 0.200／0.200 | 188 | 否 |
| 5 | 到达 | 到达 | 115.044／113.668 | 0.200／0.200 | 235 | 否 |
| 6 | 到达 | 到达 | 116.354／116.588 | 0.200／0.200 | 240 | 否 |
| 7 | 碰撞 · 矩形 7 | 碰撞 · 矩形 7 | 3.132／3.132 | 12.306／12.306 | 0 | 是 |

![长距原生轨迹](../../../runs/t817_direction_control/t895_open_side_report/LONG_ROUTES.png)

## 机制与边界

- 长距扇区 2 静动首次动作分歧在第 30800 步，共同运行时最大位置差 0.186 米。动态到达，用时 103.660 秒，车体参考点与移动柱中心最小间距 1.426 米。
- 长距扇区 3 静动首次动作分歧在第 11300 步，共同运行时最大位置差 0.473 米。动态到达，用时 104.062 秒，车体参考点与移动柱中心最小间距 0.676 米。
- 长距扇区 4 静动首次动作分歧在第 35100 步，共同运行时最大位置差 0.052 米。动态到达，用时 108.200 秒，车体参考点与移动柱中心最小间距 2.304 米。
- 长距扇区 6 静动首次动作分歧在第 100 步，共同运行时最大位置差 0.045 米。动态到达，用时 116.588 秒，车体参考点与移动柱中心最小间距 2.363 米。
- 长距扇区 7 静动逐步位姿与终止标志相同。动态碰撞 · 矩形 7，用时 3.132 秒，车体参考点与移动柱中心最小间距 4.265 米。

中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。

本轮 1,622,964／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。

[协议](T895_OPEN_SIDE_PROTOCOL.md) · [固定输入](T895_OPEN_SIDE_DESIGN.json) · [逐项结果](../../../runs/t817_direction_control/t895_open_side_report/CHECKED_RESULTS.json) · [本地索引](../../../runs/t817_direction_control/t895_open_side_report/LOCAL_READBACK.json) · [阶段计划](T895_ONWARD.md)

| 批次 | 物理步 | 独审 | 逐件读回 |
|---|---:|---|---|
| t895_open_side_panel_00 | 153,658 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_00/LOCAL_READBACK.json) |
| t895_open_side_panel_01 | 107,562 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_01/LOCAL_READBACK.json) |
| t895_open_side_panel_02 | 200,513 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_02/LOCAL_READBACK.json) |
| t895_open_side_panel_03 | 212,089 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_03/LOCAL_READBACK.json) |
| t895_open_side_panel_04 | 193,457 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_04/LOCAL_READBACK.json) |
| t895_open_side_panel_05 | 186,699 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_05/LOCAL_READBACK.json) |
| t895_open_side_panel_06 | 284,008 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_06/LOCAL_READBACK.json) |
| t895_open_side_panel_07 | 284,978 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t895_open_side_panel_07/LOCAL_READBACK.json) |
