# T502 静态与单移动障碍动态结果

动态完成冷审及本地读回 20/24 项，合计 662,231 物理步。同一冻结 T786 从相同起点运行，静态成绩来自原有独审。所有动态尝试的模型更新数为零。

| 距离 | 已独审／计划 | 静态全组到达／碰撞／超时／越界 | 同一子集静态 | 同一子集动态 | 工程缺测 | 待完成 |
|---|---:|---|---|---|---:|---:|
| 5.204 米 | 6/8 | 5／0／3／0 | 5／0／1／0 | 4／0／2／0 | 2 | 0 |
| 9.617 米 | 7/8 | 2／4／2／0 | 2／4／1／0 | 2／4／1／0 | 1 | 0 |
| 12.565 米 | 7/8 | 0／6／2／0 | 0／5／2／0 | 0／5／2／0 | 1 | 0 |

已配对任务中，0 项新增到达，1 项失去到达，1 项终局发生变化。10 项至少一次在策略观测中有雷达束击中移动圆柱，2 项接触移动圆柱。

| 任务 | 静态 | 动态 | 动态物理步 | 击中移动圆柱的决策数 | 接触对象 |
|---|---|---|---:|---:|---|
| t502_field_sector1_offset2 | 碰撞 | 碰撞 | 22,089 | 0 | real_rect_obs_0 |
| t502_field_sector1_offset3 | 碰撞 | 碰撞 | 50,268 | 0 | real_rect_obs_0 |
| t502_field_sector2_offset1 | 到达 | 到达 | 15,837 | 0 | 无 |
| t502_field_sector2_offset2 | 碰撞 | 碰撞 | 23,823 | 0 | real_circle_obs_0 |
| t502_field_sector2_offset3 | 超时 | 超时 | 83,766 | 0 | 无 |
| t502_field_sector3_offset1 | 到达 | 到达 | 20,828 | 98 | 无 |
| t502_field_sector3_offset2 | 到达 | 到达 | 37,400 | 219 | 无 |
| t502_field_sector3_offset3 | 碰撞 | 碰撞 | 32,240 | 0 | real_rect_obs_6 |
| t502_field_sector4_offset1 | 到达 | 到达 | 17,959 | 180 | 无 |
| t502_field_sector4_offset2 | 碰撞 | 碰撞 | 19,722 | 198 | real_circle_obs_8 |
| t502_field_sector4_offset3 | 超时 | 超时 | 83,766 | 0 | 无 |
| t502_field_sector5_offset1 | 到达 | 超时 | 34,697 | 68 | 无 |
| t502_field_sector5_offset2 | 到达 | 到达 | 34,529 | 173 | 无 |
| t502_field_sector5_offset3 | 碰撞 | 碰撞 | 8,389 | 0 | real_rect_obs_8 |
| t502_field_sector6_offset1 | 到达 | 到达 | 15,263 | 151 | 无 |
| t502_field_sector6_offset2 | 碰撞 | 碰撞 | 21,334 | 214 | real_rect_obs_7 |
| t502_field_sector6_offset3 | 碰撞 | 碰撞 | 40,070 | 401 | real_circle_obs_9 |
| t502_field_sector7_offset1 | 超时 | 超时 | 34,697 | 0 | 无 |
| t502_field_sector7_offset2 | 超时 | 超时 | 64,112 | 19 | 无 |
| t502_field_sector7_offset3 | 碰撞 | 碰撞 | 1,442 | 0 | real_rect_obs_7 |

首批端点保存时发生物理步计数溢出，四项已发出的任务共耗 118,298 步。其中一条 12.565 米轨迹的逐步原件记录了碰撞，完整动作与接触对象凭据缺失，四项均列为工程缺测。 [首批缺测独审](../../../runs/t817_direction_control/dynamic_t502_t786_00_recovery/CENSORED_AUDIT.json)

5.204 米的扇区 5 示例，静态安全到达，动态无接触超时。动态有 68 个决策观测到移动圆柱，结束距目标 2.59 米。 [同起点轨迹图](../../../runs/t817_direction_control/dynamic_t502_report/t502_sector5_short_static_dynamic.png)

[第 2 批独审](../../../runs/t817_direction_control/dynamic_t502_t786_01/AUDIT.json) · [第 3 批独审](../../../runs/t817_direction_control/dynamic_t502_t786_02/AUDIT.json) · [第 4 批独审](../../../runs/t817_direction_control/dynamic_t502_t786_03/AUDIT.json) · [第 5 批独审](../../../runs/t817_direction_control/dynamic_t502_t786_04/AUDIT.json) · [第 6 批独审](../../../runs/t817_direction_control/dynamic_t502_t786_05/AUDIT.json)
