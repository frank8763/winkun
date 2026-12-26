# T894 起点扰动与移动柱反向复验

**稳定性门槛未通过。** 已按固定清单发出 48 次，46 项有完整终局。长距扇区 3 的静态和动态均在工程中断时缺测。原分母保留，不补跑、不插补。

冻结 T893，起点绕目标旋转 0.5° 且朝向同转，动态柱初速度反向。周期、幅度、目标和时限不变。两项条件同时变化，不能单独归因于动态初相。每格依次为到达、碰撞、超时、缺测，各档固定 8 项。

| 环境 | 条件 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 越界 |
|---|---|---|---|---|---:|---:|
| 静态 | 原条件 | 8／0／0／0 | 8／0／0／0 | 5／3／0／0 | 21/24（87.5%） | 0 |
| 静态 | 新条件 | 8／0／0／0 | 8／0／0／0 | 5／2／0／1 | 21/24（87.5%） | 0 |
| 动态 | 原条件 | 8／0／0／0 | 8／0／0／0 | 4／4／0／0 | 20/24（83.3%） | 0 |
| 动态 | 新条件 | 8／0／0／0 | 8／0／0／0 | 4／3／0／1 | 20/24（83.3%） | 0 |

![按任务对照](../../../runs/t817_direction_control/t894_transfer_report/PANEL.png)

## 保留及变化

- 静态保留 20/21，新增 12.565 米扇区 7，确认丢失 无，保留情况未知 12.565 米扇区 3。
- 动态保留 19/20，新增 12.565 米扇区 7，确认丢失 无，保留情况未知 12.565 米扇区 3。

动态 23 条完整记录中有 17 项扫到移动柱，其中 14 项到达，实际接触移动柱 1 次。缺测项没有完整的回波记录。

## 长距各扇区

| 扇区 | 静态 | 动态 | 已记录时间（秒，静／动） |
|---:|---|---|---:|
| 0 | 到达  | 到达  | 118.808／118.174 |
| 1 | 到达  | 到达  | 95.232／95.242 |
| 2 | 到达  | 碰撞 圆柱 8 | 113.530／98.806 |
| 3 | 缺测  | 缺测  | 50.508／48.442 |
| 4 | 碰撞 矩形 9 | 碰撞 矩形 9 | 89.914／97.380 |
| 5 | 到达  | 到达  | 119.988／115.650 |
| 6 | 碰撞 矩形 9 | 碰撞 矩形 9 | 46.362／42.670 |
| 7 | 到达  | 到达  | 102.816／102.756 |

![轨迹和中断位置](../../../runs/t817_direction_control/t894_transfer_report/LONG_ROUTES.png)

## 审计边界

第五批监督枚举线程后读取 CPU 亲和性时遇到 ProcessLookupError，联动停发。原批保留 INCOMPLETE，131,719 步。冷审无新增原生步，核对 4 条完整轨迹的动作与终局，以及两条未完成前缀的账本、位姿记录、运动和终止标志。前缀分别为 25,254 和 24,221 步，无终局、无完整动作原件。后续三批仅发出原清单中未尝试的 18 项。

总计 1,602,853／2,921,200 个物理步。无新训练。已核服务退出、进程启动时钟、原件与索引的本地 SHA-256，远端未读回。每项一次，未检验跨地图、跨种子泛化。

[原协议](T894_TRANSFER_PROTOCOL.md) · [中断审计协议](T894_CENSORED_AUDIT_PROTOCOL.md) · [逐项核对](../../../runs/t817_direction_control/t894_transfer_report/CHECKED_RESULTS.json) · [本地读回](../../../runs/t817_direction_control/t894_transfer_report/LOCAL_READBACK.json)

| 批次 | 步数 | 审计 | 原件索引 |
|---|---:|---|---|
| t894_transfer_panel_00 | 257,025 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_00/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_00/LOCAL_READBACK.json) |
| t894_transfer_panel_01 | 114,186 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_01/LOCAL_READBACK.json) |
| t894_transfer_panel_02 | 202,561 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_02/LOCAL_READBACK.json) |
| t894_transfer_panel_03 | 230,727 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_03/LOCAL_READBACK.json) |
| t894_transfer_panel_04 | 131,719 | [4 终局和 2 前缀](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_04_cold/AUDIT.json) | [62 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_04/LOCAL_READBACK.json) |
| t894_transfer_panel_05 | 186,162 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_05/LOCAL_READBACK.json) |
| t894_transfer_panel_06 | 209,403 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_06/LOCAL_READBACK.json) |
| t894_transfer_panel_07 | 271,070 | [6 终局](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t894_transfer_panel_07/LOCAL_READBACK.json) |
