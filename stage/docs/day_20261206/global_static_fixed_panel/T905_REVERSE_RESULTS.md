# T905 · 方向反转后的冻结五臂验证

同一地图，交换原八条 12.565 米任务的起终点。每格依次为到达／碰撞／超时／越界，分母 8。正向沿用 T903，反向为本轮新增。所有分组均无缺测。

|策略|正向静态|正向动态|反向静态|反向动态|反向与首包完全同轨|
|---|---|---|---|---|---|
|T893|5／3／0／0|4／4／0／0|7／1／0／0|7／1／0／0|0/16|
|T895 首包|7／1／0／0|7／1／0／0|8／0／0／0|8／0／0／0|自身|
|逐包更新|7／1／0／0|7／1／0／0|8／0／0／0|8／0／0／0|14/16|
|固定向左|3／5／0／0|2／6／0／0|8／0／0／0|8／0／0／0|16/16|
|固定向右|7／1／0／0|7／1／0／0|3／5／0／0|3／5／0／0|0/16|

## T895 相对各对照的反向变化

新增和丢失按扇区列出。联合门要求同一个对照在正反两向、静动各组都不丢失到达、不增加碰撞且无越界，至少一组有新增。

|对照|静态新增|静态丢失|动态新增|动态丢失|反向过门|正反联合过门|
|---|---|---|---|---|---|---|
|T893|7|无|7|无|是|是|
|逐包更新|无|无|无|无|否|否|
|固定向左|无|无|无|无|否|是|
|固定向右|0、2、4、5、7|无|0、2、4、5、7|无|是|是|

只有和逐包更新的比较能检验时间保持的独立收益。与固定方向的比较检验选侧能力。这里没有新地图或多次独立训练。

## 逐扇区结果

每格静态／动态，最后一列为动态 T895 实际命中移动柱的决策包数。

|扇区|首包空间差|T893|T895|逐包更新|固定向左|固定向右|命中包|
|---|---:|---|---|---|---|---|---:|
|0|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|碰撞／碰撞|0|
|1|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|到达／到达|64|
|2|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|碰撞／碰撞|120|
|3|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|到达／到达|288|
|4|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|碰撞／碰撞|259|
|5|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|碰撞／碰撞|274|
|6|+1.000|到达／到达|到达／到达|到达／到达|到达／到达|到达／到达|191|
|7|+1.000|碰撞／碰撞|到达／到达|到达／到达|到达／到达|碰撞／碰撞|24|

![反向动态八扇区](../../../runs/t817_direction_control/t905_report_figures/ROUTES.png)

新增 80 项，4,506,939 步。此前 T904 无效执行 753,894 步仍计入总账。合计 5,260,833 步，剩余 1,440,447 步。零新增训练，远端未读回。

[固定协议](T905_PROTOCOL.md) · [逐项原件索引](../../../runs/t817_direction_control/t905_report/CHECKED_RESULTS.json) · [本地读回](../../../runs/t817_direction_control/t905_report/LOCAL_READBACK.json) · [旧错配结算](T904_EXECUTION_FINDINGS.md)

[1 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s00_main/AUDIT.json) · [2 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s00_constants/AUDIT.json) · [3 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s01_main/AUDIT.json) · [4 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s01_constants/AUDIT.json) · [5 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s02_main/AUDIT.json) · [6 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s02_constants/AUDIT.json) · [7 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s03_main/AUDIT.json) · [8 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s03_constants/AUDIT.json) · [9 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s04_main/AUDIT.json) · [10 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s04_constants/AUDIT.json) · [11 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s05_main/AUDIT.json) · [12 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s05_constants/AUDIT.json) · [13 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s06_main/AUDIT.json) · [14 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s06_constants/AUDIT.json) · [15 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s07_main/AUDIT.json) · [16 独审](../../../runs/t817_direction_control/memory_weighted_fork/t905_reverse_s07_constants/AUDIT.json)
