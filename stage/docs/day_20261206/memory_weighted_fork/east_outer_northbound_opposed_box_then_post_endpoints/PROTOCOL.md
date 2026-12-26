# 东侧外带北向固定根的 T501／T786 端点

唯一训练根为东侧外带左箱右柱，起点 (7.375, −7.775) 米，正北，目标 (7.375, −4.875) 米，种子 202612099120。先核静态、原冷审及恢复主算三份归档索引和全部原件。两端分别执行一次冻结 T501 与 T786，从同一积分、120 维首包、空循环状态和世界几何出发。保留 48 束、局部状态、单一真实命令出口、0.002 秒物理步和每 100 步保持。每臂上限 34,697 步，总限 69,394 步。各角色在首个命令前按原生零步复核场景、积分、首包、两移动形状和碰撞树叶。 [固定根](../east_outer_northbound_opposed_box_then_post/ROOT.json) · [静态资格](../east_outer_northbound_opposed_box_then_post/FINDINGS.md) · [配对零步](../east_outer_northbound_opposed_box_then_post_zero_step_recovery/FINDINGS.md)

记录到达、碰撞和超时。场界 x∈[−7,9]、y∈[−10,7]、姿态域、接触不一致或证据缺测在第一处行政截停并保留已耗物理步。完整安全到达与完整碰撞或超时构成异终局，优先 T501 未到达而 T786 安全到达。复核完整物理行、控制保持、首次不同命令、共同保持长度和逐物理步的最小目标距离。两角色读取关闭原件并重算对方与自己的实际控制与终局，冷审复核阶段限零原生物理。独立统计单位为训练家族。 [端点模板](../south_inner_eastbound_opposed_long_box_post_endpoints/PROTOCOL.md) · [原终局资格](../endpoint_qualification/PROTOCOL.md) · [反向资格](../reverse_qualification/PROTOCOL.md)

原生端点在 CPU14／15 各用不同完整物理核的一逻辑线程、独占一目录、单线程和 CPU-only。准入 120 秒，含 SMT 连续隔离 30 秒，运行持续检查及原截止内的暂停恢复。科学总限 520 秒，两角色各 370 秒含冷审。最多两次初始化及两次原生回合，采样、优化器、训练及额外验收限零。合计 8 GiB 零 Swap，盘余 >40 GiB、runs 9.95 GiB 加 128 MiB 预留，单件 8 MiB，块与全原件备份各 18 MiB。原件及索引读回准入 40 秒、传输 150 秒。任何缺测、提前收尾和已完成的端点均留档。

复核配对设计和原作者少样本评估工具，锁共同初态用于降低这一对端点的比较噪声。Simchowitz 等给出的连续动作反馈反例支持保留实际闭环终局和首次命令分歧。本块只测一个预锁训练家族，报告配对事实和所有停止原因。 [配对设计](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf#page=33) · [少样本评估](https://agarwl.github.io/rliable/) · [作者实现](https://github.com/google-research/rliable) · [连续动作反例](https://proceedings.mlr.press/v291/simchowitz25a.html)
