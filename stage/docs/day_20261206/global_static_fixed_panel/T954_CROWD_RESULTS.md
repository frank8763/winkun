# T954 DS-RNN 五人场景结果

2026-12-14。用 T952 同一冻结 Actor 在 T936 原四项五人回放上做一次固定复核。4/4 条完成，189,917 步，独审 AUDIT_PASS，三条原成功全部保留。

|系统|固定分母|到达|碰撞|超时|越界|保留原到达|
|---|---:|---:|---:|---:|---:|---:|
|T952|4|3|1|0|0|3|

案例 0、1、3 与 T936 逐步相同并到达。案例 2 仍在遮挡后碰撞，不能声称超过 DS-RNN 作者 4/4，也不能声称超过同底盘移植。

[独审](../../../runs/t817_direction_control/t954_crowd/audit/RESULT.json) · [原件读回](../../../runs/t817_direction_control/t954_crowd/LOCAL_READBACK.json) · [报告图](../../../runs/t817_direction_control/t954_report/CROWD.png)
