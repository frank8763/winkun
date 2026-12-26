from t1178_control import *
out=R/'t1205_body_yaw_rear_tilt_r1c'
report='''# T1205-R1C 预检报告

`COLD_BASE`、`INDEPENDENT` 和 `RESULT` 三个角色均完成。COLD_BASE 检查 648 条原 TRAIN 的六帧 packet、当拍动作、时间和单位边界，并检查 572 条 T1184 COLD6 数组的形状和 SHA-256。独立角色使用第二套字节解析实现，显式重新执行单位检查，以登记冻结路径作为唯一键，与 COLD_BASE 的行摘要和 COLD6 摘要完全一致。

通过条件是输入合同一致，不是科学预测或安全门通过。`labels_read=false`。没有读取 qpos、终止、接触或留出标签，没有拟合、物理积分、策略查询、优化器步、风险头、Q 或 Actor 更新。输出记录 `fit_count=648`、`grid_count=572`，`independent_match=true`，`physical_steps=0`、`optimizer_steps=0`、`actor_updates=0`。

原 T1205 的重复字段失败、R1 的历史状态断言失败、R1A 的 `check_units` 导入失败和 R1B 的非唯一键失败均保留在各自目录，未覆盖。远端未核。T1205 的科学几何预测、B1106/B1107/B1128 漏报误报、Q 排序、动作支持、闭环及全部训练前硬门仍未完成，Actor 继续 NO-GO。
'''
entry='''2026-12-20 **T1205-R1C 输入合同预检和独立审计通过，科学预测与 Actor 仍 NO-GO。** [修订协议](day_20261206/global_static_fixed_panel/T1205_R1C_BODY_YAW_REAR_TILT_PREFLIGHT.md) · [登记](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/REGISTRATION.json) · [COLD_BASE](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/COLD_BASE.json) · [独立审计](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/INDEPENDENT.json) · [结果](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/RESULT.json) · [报告](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/REPORT.md) · [本地读回](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1205_body_yaw_rear_tilt_r1c/RECEIPT.sha256)

R1C 对 648 条 TRAIN 六帧 packet 与当拍动作完成输入合同检查，对 572 条 T1184 COLD6 数组完成形状与散列核验。独立字节解析与 COLD_BASE 的行摘要、网格摘要完全一致，`labels_read=false`。没有 qpos、终止或接触标签读取，没有拟合、物理积分、策略查询、风险头、Q、优化器或 Actor 更新，`physical_steps=0`、`optimizer_steps=0`、`actor_updates=0`。原 T1205、R1、R1A、R1B 的工程失败原件保留不变。该结果只是输入合同预检，不产生横移、偏航、后轮倾斜预测，也不解除任何训练前硬门，Actor 继续 NO-GO，远端未核。\n'''
seal(out,report,entry,'8b233b4e6c116d4b527ac0e53164cf9de206de07b9da8975d1bf77cd0407128e','c1e77542a42bf48009eb0d4f54824fbdd12abc9fcdb52b27b8eb8e604a15ffe9')
