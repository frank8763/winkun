# T1280A　仅接续双人射线装配中断的主算和未执行阶段

[原协议](T1280_HISTORY_FLOW.md) · [原登记](../../../runs/t817_direction_control/t1280_history_flow/REGISTRATION.json) · [合成](../../../runs/t817_direction_control/t1280_history_flow/FIXTURE.json) · [已完成的独立预测](../../../runs/t817_direction_control/t1280_history_flow/FORECAST.json) · [显存故障](../../../runs/t817_direction_control/t1280_history_flow/MAIN_FORECAST_EXCEPTION.json) · [停机](../../../runs/t817_direction_control/t1280_history_flow/FAILURE_1798254188436275777.json)

原 12 件共 96983437 字节保留。主路首批 12 臂×1200 步的位姿与命令中间量已计算，双人坐标被展成 (28800,2)，与 (14400,1,2) 相减生成错误广播，在计算第一组射线距离之前耗尽显存。未返回任何完整主路臂、未写主预报、未启动封存或评分，不追认主路结果。保留原独审 610 臂及四例合成，严格只读引用，不重派。

接续主路仅修正人坐标形状为 (步,2,2)，逐字核差，评分仅修正独审预报路径。原输入与预算、分区、假设、判据不变。首批中途丢失的临时装配需重建，单列最多 14400 步中间量开销，未产生有效射线或完整预报。主路有效预报仍限一次 738400 步。仅接续主预报、双封、独立评分、主评分、比较五阶段各一次，各 ≤150 秒，工池 ≤125 秒，接续限 161 MiB，含原档总计 ≤256 MiB。先双封再读取评分标签，旧故障全保留。五锁与资源约束同原协议。无新候选、拟合、训练或外验。
