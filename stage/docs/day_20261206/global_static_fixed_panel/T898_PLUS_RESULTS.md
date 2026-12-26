# T898 相邻起点复验

初态旋转 +0.30°，移动柱起始速度反向，位姿和运动相位的影响不可分离。冻结 T895 策略。

各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。

| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 静态 | T898 | 8／0／0 | 8／0／0 | 8／0／0 | 24/24 | 100.0% | 0／0 |
| 动态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 动态 | T898 | 8／0／0 | 8／0／0 | 8／0／0 | 24/24 | 100.0% | 0／0 |

**预定门槛通过。** 要求在新条件下逐项保留原成功，静动分别不增加碰撞，无越界及缺测。

![逐项核对](../../../runs/t817_direction_control/t898_plus_report/PANEL.png)

## 逐项变化与移动柱暴露

- 静态保留 23/23，新增 12.565 米扇区 7，丢失 无。碰撞从 1 次变为 0 次。
- 动态保留 23/23，新增 12.565 米扇区 7，丢失 无。碰撞从 1 次变为 0 次。

长距扇区 4、6 静动全部到达目标达成。两种环境各至少 23/24 目标达成。

动态 17/24 项的决策雷达扫到移动柱，其中 17 项安全到达。直接接触移动柱 0 次。

此处保留、新增、丢失均按原扇区和距离编号配对。静态和动态在每对任务共享新起点。该组单列，未合并原任务分母。

## 长距各扇区

| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |
|---:|---|---|---:|---:|---:|---|
| 0 | 到达 | 到达 | 99.874／99.874 | 0.200／0.200 | 0 | 是 |
| 1 | 到达 | 到达 | 100.948／100.952 | 0.200／0.200 | 67 | 否 |
| 2 | 到达 | 到达 | 102.590／102.588 | 0.200／0.200 | 205 | 否 |
| 3 | 到达 | 到达 | 104.012／104.160 | 0.200／0.200 | 274 | 否 |
| 4 | 到达 | 到达 | 109.426／108.374 | 0.200／0.200 | 188 | 否 |
| 5 | 到达 | 到达 | 118.288／119.306 | 0.200／0.200 | 257 | 否 |
| 6 | 到达 | 到达 | 114.978／115.478 | 0.200／0.200 | 225 | 否 |
| 7 | 到达 | 到达 | 100.392／100.428 | 0.200／0.200 | 27 | 否 |

![长距原生轨迹](../../../runs/t817_direction_control/t898_plus_report/LONG_ROUTES.png)

## 机制与边界

- 长距扇区 2 静动首次动作分歧在第 30800 步，共同运行时最大位置差 0.028 米。动态到达，用时 102.588 秒，车体参考点与移动柱中心最小间距 1.637 米。
- 长距扇区 3 静动首次动作分歧在第 12700 步，共同运行时最大位置差 0.159 米。动态到达，用时 104.160 秒，车体参考点与移动柱中心最小间距 0.923 米。
- 长距扇区 4 静动首次动作分歧在第 35100 步，共同运行时最大位置差 0.175 米。动态到达，用时 108.374 秒，车体参考点与移动柱中心最小间距 2.364 米。
- 长距扇区 6 静动首次动作分歧在第 100 步，共同运行时最大位置差 0.086 米。动态到达，用时 115.478 秒，车体参考点与移动柱中心最小间距 2.465 米。
- 长距扇区 7 静动首次动作分歧在第 15700 步，共同运行时最大位置差 0.007 米。动态到达，用时 100.428 秒，车体参考点与移动柱中心最小间距 3.670 米。

中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。

本轮 1,731,141／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。

[协议](T897_T898_CONFIRMATION_PROTOCOL.md) · [固定输入](T898_PLUS_DESIGN.json) · [逐项结果](../../../runs/t817_direction_control/t898_plus_report/CHECKED_RESULTS.json) · [本地索引](../../../runs/t817_direction_control/t898_plus_report/LOCAL_READBACK.json) · [阶段计划](T895_ONWARD.md)

| 批次 | 物理步 | 独审 | 逐件读回 |
|---|---:|---|---|
| t898_plus_panel_00 | 255,237 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_00/LOCAL_READBACK.json) |
| t898_plus_panel_01 | 113,316 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_01/LOCAL_READBACK.json) |
| t898_plus_panel_02 | 202,172 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_02/LOCAL_READBACK.json) |
| t898_plus_panel_03 | 213,576 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_03/LOCAL_READBACK.json) |
| t898_plus_panel_04 | 190,684 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_04/LOCAL_READBACK.json) |
| t898_plus_panel_05 | 188,274 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_05/LOCAL_READBACK.json) |
| t898_plus_panel_06 | 285,540 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_06/LOCAL_READBACK.json) |
| t898_plus_panel_07 | 282,342 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t898_plus_panel_07/LOCAL_READBACK.json) |
