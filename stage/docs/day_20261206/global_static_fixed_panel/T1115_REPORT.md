# T1115 几何可行性标签审计结果

T1115 只读 T1110 自然行驶和 B4 高驱负转的 64 条记录，以及 T1112 已封存的几何上界。没有新物理、拟合、风险头、Q 代理或 Actor 更新。

|分组|记录|可评估交会|几何上界 <50 mm|上界 ≥50 但实际失守|全程双人 ≥50 mm|
|---|---:|---:|---:|---:|---:|
|全部 B0+B4|64|43|17|20|6|
|窄布局|32|17|17|0|0|
|宽布局|32|26|0|20|6|
|B0|32|16|6|8|2|
|B4|32|27|11|12|4|

碰撞提前终止的记录没有被补成安全或几何可行。窄布局的 17 条可评估交会姿态全部具有约 40 mm 的几何上界，因此当前姿态下无法达到 50 mm。宽布局的 26 条可评估姿态上界均在约 90 mm，仍有 20 条实际失守，属于动作时序或响应问题。该拆分只可用于构造删失和几何可行性标签，不能作为当前时刻输入。

本地复算通过。参数更新 0，优化器步 0，真实 Actor 更新 0，闭环收益未测。训练门仍 NO-GO。

- [协议](T1115_FEASIBILITY_AUDIT.md)
- [独立复算](../../../runs/t817_direction_control/t1115_feasibility_audit_v3/INDEPENDENT.json)
- [结果](../../../runs/t817_direction_control/t1115_feasibility_audit_v3/RESULT.json)
- [本地读回](../../../runs/t817_direction_control/t1115_feasibility_audit_v3/LOCAL_READBACK.json)
- [SHA-256](../../../runs/t817_direction_control/t1115_feasibility_audit_v3/SHA256.txt)
