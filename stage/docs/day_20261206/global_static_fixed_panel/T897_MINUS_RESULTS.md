# T897 相邻起点复验

初态旋转 −0.30°，移动柱运动与原条件相同。冻结 T895 策略。

各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。

| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 静态 | T897 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 动态 | T895 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |
| 动态 | T897 | 8／0／0 | 8／0／0 | 7／1／0 | 23/24 | 95.8% | 0／0 |

**预定门槛通过。** 要求在新条件下逐项保留原成功，静动分别不增加碰撞，无越界及缺测。

![逐项核对](../../../runs/t817_direction_control/t897_minus_report/PANEL.png)

## 逐项变化与移动柱暴露

- 静态保留 23/23，新增 无，丢失 无。碰撞从 1 次变为 1 次。
- 动态保留 23/23，新增 无，丢失 无。碰撞从 1 次变为 1 次。

长距扇区 4、6 静动全部到达目标达成。两种环境各至少 23/24 目标达成。

动态 17/24 项的决策雷达扫到移动柱，其中 17 项安全到达。直接接触移动柱 0 次。

此处保留、新增、丢失均按原扇区和距离编号配对。静态和动态在每对任务共享新起点。该组单列，未合并原任务分母。

## 长距各扇区

| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |
|---:|---|---|---:|---:|---:|---|
| 0 | 到达 | 到达 | 99.870／99.870 | 0.200／0.200 | 0 | 是 |
| 1 | 到达 | 到达 | 100.840／100.848 | 0.200／0.200 | 68 | 否 |
| 2 | 到达 | 到达 | 102.396／103.228 | 0.200／0.200 | 199 | 否 |
| 3 | 到达 | 到达 | 108.112／105.564 | 0.200／0.200 | 249 | 否 |
| 4 | 到达 | 到达 | 107.570／107.902 | 0.200／0.200 | 189 | 否 |
| 5 | 到达 | 到达 | 114.462／114.340 | 0.200／0.200 | 238 | 否 |
| 6 | 到达 | 到达 | 117.238／117.002 | 0.200／0.200 | 244 | 否 |
| 7 | 碰撞 · 矩形 7 | 碰撞 · 矩形 7 | 2.996／2.996 | 12.299／12.299 | 0 | 是 |

![长距原生轨迹](../../../runs/t817_direction_control/t897_minus_report/LONG_ROUTES.png)

## 机制与边界

- 长距扇区 2 静动首次动作分歧在第 30700 步，共同运行时最大位置差 0.148 米。动态到达，用时 103.228 秒，车体参考点与移动柱中心最小间距 1.417 米。
- 长距扇区 3 静动首次动作分歧在第 14600 步，共同运行时最大位置差 0.577 米。动态到达，用时 105.564 秒，车体参考点与移动柱中心最小间距 0.708 米。
- 长距扇区 4 静动首次动作分歧在第 35000 步，共同运行时最大位置差 0.065 米。动态到达，用时 107.902 秒，车体参考点与移动柱中心最小间距 2.300 米。
- 长距扇区 6 静动首次动作分歧在第 100 步，共同运行时最大位置差 0.058 米。动态到达，用时 117.002 秒，车体参考点与移动柱中心最小间距 2.338 米。
- 长距扇区 7 静动逐步位姿与终止标志相同。动态碰撞 · 矩形 7，用时 2.996 秒，车体参考点与移动柱中心最小间距 4.220 米。

中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。

本轮 1,619,759／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。

[协议](T897_T898_CONFIRMATION_PROTOCOL.md) · [固定输入](T897_MINUS_DESIGN.json) · [逐项结果](../../../runs/t817_direction_control/t897_minus_report/CHECKED_RESULTS.json) · [本地索引](../../../runs/t817_direction_control/t897_minus_report/LOCAL_READBACK.json) · [阶段计划](T895_ONWARD.md)

| 批次 | 物理步 | 独审 | 逐件读回 |
|---|---:|---|---|
| t897_minus_panel_00 | 153,153 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_00/LOCAL_READBACK.json) |
| t897_minus_panel_01 | 108,107 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_01/LOCAL_READBACK.json) |
| t897_minus_panel_02 | 200,869 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_02/LOCAL_READBACK.json) |
| t897_minus_panel_03 | 211,066 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_03/LOCAL_READBACK.json) |
| t897_minus_panel_04 | 193,296 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_04/LOCAL_READBACK.json) |
| t897_minus_panel_05 | 185,905 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_05/LOCAL_READBACK.json) |
| t897_minus_panel_06 | 285,512 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_06/LOCAL_READBACK.json) |
| t897_minus_panel_07 | 281,851 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t897_minus_panel_07/LOCAL_READBACK.json) |
