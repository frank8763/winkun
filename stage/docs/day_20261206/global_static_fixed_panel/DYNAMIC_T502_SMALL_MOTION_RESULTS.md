# T502 全场小幅运动障碍复验结果

固定 24 项，已尝试 24 项，独审及本地读回 24 项，合计 787,236／1,460,600 物理步，零模型更新。

终局按到达／碰撞／超时／越界排列。原 0.45 米条件在固定分母上保留四项工程缺测。

| 距离 | 固定项数 | 原静态 | 原 0.45 米动态 | 新 0.25 米动态 | 新轮工程缺测 | 尚未尝试 |
|---|---:|---|---|---|---:|---:|
| 5.204 米 | 8 | 5／0／3／0 | 4／0／2／0 | 5／0／3／0 | 0 | 0 |
| 9.617 米 | 8 | 2／4／2／0 | 2／4／1／0 | 3／4／1／0 | 0 | 0 |
| 12.565 米 | 8 | 0／6／2／0 | 0／5／2／0 | 0／6／2／0 | 0 | 0 |

| 同任务对照 | 可比任务 | 新增到达 | 丢失到达 | 碰撞数变化 | 终局变化 |
|---|---:|---:|---:|---:|---:|
| 原静态 | 24 | 1 | 0 | +0 | 1 |
| 原 0.45 米动态 | 20 | 2 | 0 | +0 | 2 |

新轮有 10 项的策略激光观测命中移动圆柱，1 项与移动圆柱接触。

| 固定任务 | 静态 | 原 0.45 米动态 | 新 0.25 米动态 | 新轮物理步 | 移动圆柱命中观测数 |
|---|---|---|---|---:|---:|
| t502_field_sector0_offset1 | 超时 | 缺测 | 超时 | 34697 | 0 |
| t502_field_sector0_offset2 | 超时 | 缺测 | 超时 | 64112 | 0 |
| t502_field_sector0_offset3 | 碰撞 | 缺测 | 碰撞 | 28969 | 0 |
| t502_field_sector1_offset1 | 超时 | 缺测 | 超时 | 34697 | 0 |
| t502_field_sector1_offset2 | 碰撞 | 碰撞 | 碰撞 | 22089 | 0 |
| t502_field_sector1_offset3 | 碰撞 | 碰撞 | 碰撞 | 50268 | 0 |
| t502_field_sector2_offset1 | 到达 | 到达 | 到达 | 15837 | 0 |
| t502_field_sector2_offset2 | 碰撞 | 碰撞 | 碰撞 | 23823 | 0 |
| t502_field_sector2_offset3 | 超时 | 超时 | 超时 | 83766 | 0 |
| t502_field_sector3_offset1 | 到达 | 到达 | 到达 | 19985 | 84 |
| t502_field_sector3_offset2 | 到达 | 到达 | 到达 | 37415 | 220 |
| t502_field_sector3_offset3 | 碰撞 | 碰撞 | 碰撞 | 32240 | 0 |
| t502_field_sector4_offset1 | 到达 | 到达 | 到达 | 17421 | 175 |
| t502_field_sector4_offset2 | 碰撞 | 碰撞 | 碰撞 | 19691 | 197 |
| t502_field_sector4_offset3 | 超时 | 超时 | 超时 | 83766 | 0 |
| t502_field_sector5_offset1 | 到达 | 超时 | 到达 | 16818 | 72 |
| t502_field_sector5_offset2 | 到达 | 到达 | 到达 | 34489 | 173 |
| t502_field_sector5_offset3 | 碰撞 | 碰撞 | 碰撞 | 8389 | 0 |
| t502_field_sector6_offset1 | 到达 | 到达 | 到达 | 15337 | 153 |
| t502_field_sector6_offset2 | 碰撞 | 碰撞 | 碰撞 | 21143 | 212 |
| t502_field_sector6_offset3 | 碰撞 | 碰撞 | 碰撞 | 47900 | 454 |
| t502_field_sector7_offset1 | 超时 | 超时 | 超时 | 34697 | 0 |
| t502_field_sector7_offset2 | 超时 | 超时 | 到达 | 38245 | 20 |
| t502_field_sector7_offset3 | 碰撞 | 碰撞 | 碰撞 | 1442 | 0 |

[复验协议](DYNAMIC_T502_SMALL_MOTION_PROTOCOL.md) · [相关工作](DYNAMIC_T502_SMALL_MOTION_LITERATURE.md) · [逐项数据](DYNAMIC_T502_SMALL_MOTION_RESULTS.json)

[第 1 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_00/AUDIT.json) · [第 2 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_01/AUDIT.json) · [第 3 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_02/AUDIT.json) · [第 4 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_03/AUDIT.json) · [第 5 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_04/AUDIT.json) · [第 6 批独审](../../../runs/t817_direction_control/dynamic_t502_small_motion_05/AUDIT.json)

## 终局变化与归档

在原动态可比的 20 项中，5.204 米扇区 5 与 9.617 米扇区 7 由超时变为安全到达，碰撞数保持 9 项。5.204 米个案在小幅档的第 16,818 步安全到达，终距 0.199914 米，同任务原 0.45 米档的最小余距为 0.201228 米。9.617 米扇区 7 的原静态和原动态均超时，小幅档在第 38,245 步安全到达。最长组仍 0/8。[扇区 5 距目标曲线](../../../runs/t817_direction_control/dynamic_t502_small_motion_report/t502_sector5_goal_distance.png)

六批 264 件原件、66,120,015 字节已在本地逐件读回。首批启动后文献笔记更新了一处表述，首批登记时版本已另存并逐字节核对 SHA-256。原生入口、任务、模型和协议的指纹均通过。远端读回待补。[首批锁定文献笔记](DYNAMIC_T502_SMALL_MOTION_LITERATURE_AT_REGISTRATION.md)
