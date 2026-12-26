# 南墙安全训练档案的前向近距和低轮速覆盖

只读南墙内侧同一独立训练根的两条冻结安全轨迹，沿用已审入场区间与原安全终局。中央开口的半轮速局部响应提供固定动作幅度，本块检验既有安全训练轨迹是否自然包含同类前向近距与低轮速并存的连续观测。每条轨迹只从原重置至原首次越墙端之前筛查。固定原 48 束 LiDAR 前向 ±15°，真实最小首返回不超过 1.00 米，实执行归一化驱动不超过已实测半轮速的指令。报告前向命中、低驱动命中、联合命中及最长连续长度。八个连续真实决策才提出候选训练片段。首返回只按传感器记录解释，无需借用环境障碍物身份。 [南墙双臂安全终局](../south_inner_passage_endpoints/FINDINGS.md) · [既有入场区间](../south_inner_passage_coverage/FINDINGS.md) · [中央开口半轮速命令](../center_gap_drive_hold_mapping_repair/FINDINGS.md)

主算使用向量计算，冷审逐行计算，从各自对应的旧摘要核原始实执行转向、驱动、连贯性、物理时钟及原生结局。未满足八决策门则关闭这两条档案的该类覆盖。若满足，仍仅登记为同一训练根的候选数据。此范围不需要采集或改用开发、留出或封存任务，不推进权重训练。

2026-12-07 核 DART 作者稿与实际和意图动作采集实现。其扰动监督用于扩大恢复状态覆盖。这里复用自身自主安全档案的实际执行，固定的是一个观测与执行覆盖问题。前向局部间距和低驱动是来源描述量，新条件下的安全终局仍由独立原生块判定。 [DART 作者稿](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf) · [作者采集代码](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py) · [速度与距离的参考](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1996_1/fox_dieter_1996_1.pdf)

主审各 80 秒、初等 120 秒、外层 470 秒、备份读回 130 秒，新增 1 MiB、单件 128 KiB。零新增原生、物理、模型前向、采样、优化器。CPU14 单线程 CPU-only、含 SMT 物理核连续隔离 30 秒、8 GiB 零 Swap 和现有盘限。
