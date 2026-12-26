# 加宽布局两份安全采样的近障碍来源核验

固定读取 T866 每个训练家族首次登记随机流的两份加宽安全档案，以及同一冻结 T786、场景、初态、目标和物理时钟的 T864 确定性档案。两个训练家族在原合同已锁，随机流选择沿用既有顺序。四份原件均已独审并读回。检查这两份安全轨迹能否提供近障碍行驶史，作为独立适应分支的输入准备。原冻结双端点的反向资格仍依各自确定性闭环终局。 [采样合同](../../t866_wide_matched_sampling_support/PROTOCOL.md) · [确定性基线](../../t864_wide_training_root_qualification/FINDINGS.md) · [待补的来源证据](../center_gap_collision_trace_recovery/NEXT.md)

沿用中央开口诊断的前向 ±15° 和 1.00／0.50 米距离标准。逐条报告首入带决策、近带及后续走出 1.00 米带的采样点、真实两轴动作和前八次已执行决策是否完整。安全到达的轨迹若存在完整八步历史、入 0.50 米带后出现连续五个前向读数超过 1.00 米，则标为具有可用的近障碍及随后观测片段。转动与遮挡也可改变读数，不能由此给障碍物身份或避让因果下结论。主算用数组窗口，独审逐项用原 LiDAR 和动作重算。 [中央开口弧段](../center_gap_collision_trace_recovery/FINDINGS.md)

2026-12-06 核对 DART 论文及作者采集代码入口的覆盖思路，并参考 Pardo 等的环境时间限制与采集截断区分。Stage 只读既有自主轨迹，保持真实执行命令、原物理时钟和终止定义。仿真时限按原任务终点核查，四档均为完整记录。 [DART 论文](https://proceedings.mlr.press/v78/laskey17a.html) · [作者实现](https://github.com/BerkeleyAutomation/DART) · [时间限制论文](https://proceedings.mlr.press/v80/pardo18a)

主审各 75 秒，初等 120 秒，总墙钟 450 秒，备份读回 120 秒，新增 1 MiB、单件 128 KiB。CPU14 单线程 CPU-only、SMT 连续隔离 30 秒、8 GiB 零 Swap，沿用磁盘限额。零新原生、物理、前向、采样和优化器。任一身份不符按实际结果收尾。
