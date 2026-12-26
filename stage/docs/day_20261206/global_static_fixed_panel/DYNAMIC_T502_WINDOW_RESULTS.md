# T502 全场单周期减幅结果

固定 24 项，已尝试 24 项，独审及本地读回 24 项。共 791,198／1,460,600 物理步，零训练更新。远端读回待补。

各档终局按到达／碰撞／超时／越界排列。

| 距离 | 固定项 | 静态 | 恒定 ±0.45 米 | 恒定 ±0.25 米 | 单周期减幅 | 大幅缺测 | 新条件缺测 | 新条件待跑 |
|---|---:|---|---|---|---|---:|---:|---:|
| 5.204 米 | 8 | 5／0／3／0 | 4／0／2／0 | 5／0／3／0 | 5／0／3／0 | 2 | 0 | 0 |
| 9.617 米 | 8 | 2／4／2／0 | 2／4／1／0 | 3／4／1／0 | 3／4／1／0 | 1 | 0 | 0 |
| 12.565 米 | 8 | 0／6／2／0 | 0／5／2／0 | 0／6／2／0 | 0／6／2／0 | 1 | 0 | 0 |

| 原档对照 | 可比项 | 新增到达 | 丢失到达 | 碰撞数变化 |
|---|---:|---:|---:|---:|
| 静态 | 24 | 1 | 0 | +0 |
| 恒定 ±0.45 米 | 20 | 2 | 0 | +0 |
| 恒定 ±0.25 米 | 24 | 0 | 0 | +0 |

新条件有 10 项命中移动圆柱，1 项与移动圆柱接触。

| 固定任务 | 减幅物理步 | 静态 | ±0.45 米 | ±0.25 米 | 单周期 | 最近目标距离（米） | 命中包数 |
|---|---:|---|---|---|---|---:|---:|
| t502_field_sector0_offset1 | 0–6000 | 超时 | 缺测 | 超时 | 超时 | 0.275539 | 0 |
| t502_field_sector0_offset2 | 0–6000 | 超时 | 缺测 | 超时 | 超时 | 0.601421 | 0 |
| t502_field_sector0_offset3 | 0–6000 | 碰撞 | 缺测 | 碰撞 | 碰撞 | 9.012588 | 0 |
| t502_field_sector1_offset1 | 0–6000 | 超时 | 缺测 | 超时 | 超时 | 0.429845 | 0 |
| t502_field_sector1_offset2 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 5.324704 | 0 |
| t502_field_sector1_offset3 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 7.990757 | 0 |
| t502_field_sector2_offset1 | 0–6000 | 到达 | 到达 | 到达 | 到达 | 0.199745 | 0 |
| t502_field_sector2_offset2 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 5.565161 | 0 |
| t502_field_sector2_offset3 | 0–6000 | 超时 | 超时 | 超时 | 超时 | 7.235022 | 0 |
| t502_field_sector3_offset1 | 6000–12000 | 到达 | 到达 | 到达 | 到达 | 0.199924 | 107 |
| t502_field_sector3_offset2 | 12000–18000 | 到达 | 到达 | 到达 | 到达 | 0.199711 | 221 |
| t502_field_sector3_offset3 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 10.178841 | 0 |
| t502_field_sector4_offset1 | 0–6000 | 到达 | 到达 | 到达 | 到达 | 0.199855 | 176 |
| t502_field_sector4_offset2 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 5.884038 | 199 |
| t502_field_sector4_offset3 | 0–6000 | 超时 | 超时 | 超时 | 超时 | 6.854029 | 0 |
| t502_field_sector5_offset1 | 0–6000 | 到达 | 超时 | 到达 | 到达 | 0.199926 | 70 |
| t502_field_sector5_offset2 | 12000–18000 | 到达 | 到达 | 到达 | 到达 | 0.199943 | 171 |
| t502_field_sector5_offset3 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 11.092026 | 0 |
| t502_field_sector6_offset1 | 0–6000 | 到达 | 到达 | 到达 | 到达 | 0.199763 | 152 |
| t502_field_sector6_offset2 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 5.445675 | 213 |
| t502_field_sector6_offset3 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 7.911317 | 470 |
| t502_field_sector7_offset1 | 0–6000 | 超时 | 超时 | 超时 | 超时 | 0.330147 | 0 |
| t502_field_sector7_offset2 | 12000–18000 | 超时 | 超时 | 到达 | 到达 | 0.199895 | 20 |
| t502_field_sector7_offset3 | 0–6000 | 碰撞 | 碰撞 | 碰撞 | 碰撞 | 12.293768 | 0 |

[协议](DYNAMIC_T502_WINDOW_PROTOCOL.md) · [固定时窗](DYNAMIC_T502_WINDOW_PANEL.json) · [逐项结果](DYNAMIC_T502_WINDOW_RESULTS.json)

[第 1 批独审](../../../runs/t817_direction_control/dynamic_t502_window_00/AUDIT.json) · [第 2 批独审](../../../runs/t817_direction_control/dynamic_t502_window_01/AUDIT.json) · [第 3 批独审](../../../runs/t817_direction_control/dynamic_t502_window_02/AUDIT.json) · [第 4 批独审](../../../runs/t817_direction_control/dynamic_t502_window_03/AUDIT.json) · [第 5 批独审](../../../runs/t817_direction_control/dynamic_t502_window_04_recovery/AUDIT.json) · [第 6 批独审](../../../runs/t817_direction_control/dynamic_t502_window_05/AUDIT.json) · [第 7 批独审](../../../runs/t817_direction_control/dynamic_t502_window_06/AUDIT.json)

第 5 批零步预检停发已保留，恢复用已审原生首位姿进行逐位核验。 [工程接续](DYNAMIC_T502_WINDOW_PREFLIGHT_RECOVERY.md) · [两重点任务轨迹](../../../runs/t817_direction_control/dynamic_t502_window_report/T502_WINDOW_FOCUS.png)
