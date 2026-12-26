### T1324　只共享一个输出，两种结构各通过 13/13 组离线可行性检验

[报告](../runs/t817_direction_control/t1324_output_sharing/REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1324_OUTPUT_SHARING.md) · [登记](../runs/t817_direction_control/t1324_output_sharing/REGISTRATION.json) · [独审](../runs/t817_direction_control/t1324_output_sharing/INDEPENDENT.json) · [主算](../runs/t817_direction_control/t1324_output_sharing/MAIN.json) · [验收](../runs/t817_direction_control/t1324_output_sharing/RESULT.json) · [收据](../runs/t817_direction_control/t1324_output_sharing/RECEIPT.sha256)

共享驱动或共享转向各保住 9 组、解开含 F04 和 F07 的 4 组冲突。所有组都有共享非零且对约束有可见投影的见证。强制共享坐标为零只剩 5/13 和 1/13，原冲突四组均不再可行。两路 232 项判定一致。只证实按成员留自由度的几何可行性，未证明一套策略可从观测实现，也未测新闭环收益。下一步应检验同一连续观测映射能否稳定产生所需差异，禁止按身份选路。TRAIN 离线，无新增 EVAL 评分、重置、仿真、Actor 更新或 T1313 额度消耗。双人全程 50 mm、回退 A 与旧门 NO-GO 保留。封存时远端未核，归档另记。

