# 新布局资格前先检验既有西侧轨迹的空间分离

固定选择最早登记的西侧外缘根 train_endpoint_west_flank。它在北侧西向绕墙根之前已锁定，起点、目标和重置均属于不同训练谱系。两个冻结端点的完整原生档案均已独审和远端读回。该回合两端点都到达，接下来只检查两者在原成功轨迹中的实际通行空间是否发生分离。中央开口及斜穿两对档案均显示两分支发生了相同类型的失效。 [固定四根](../endpoint_qualification/ROOTS.json) · [完整终局](../endpoint_qualification/FINDINGS.md) · [中央开口](../center_gap_collision_trace_recovery/FINDINGS.md) · [斜穿结果](../diagonal_cross_endpoint/FINDINGS.md)

本只读块固定西侧原配对的两趟已审轨迹。按决策点实测位置连接线段，双向比较每个位置到另一轨迹整个折线的最短平面距离，同时报告同决策索引的位置差以及对齐累计弧长的航向差。去除终点 0.65 米范围，避免把进门时刻差计作路径分离。5 厘米是原北侧分析的描述性参照。若两个方向都达不到连续八个原决策点相距至少 5 厘米，则不据此提出新几何。达到该值也只说明存在几何差异，原生前还须核固定车体包络、净空、初态和目标。主算和冷审分别用线段投影和逐段标量距离核对，形状、顺序、来源及场景身份逐 SHA 锁定。空间折线仅用于训练场景准备，两条自主分支仍只用局部观测。 [原 0.65 米距离带](../terminal_geometry/PROTOCOL.md) · [原八步历史方案](../../MEMORY_WEIGHTED_NAVIGATION_EXPERIMENT_PLAN.md)

锁定预算为 0 新物理、前向、优化器及采样，主审各 75 秒、连续隔离初等待 120 秒、科学外层 450 秒、读回 120 秒、1 MiB。从第一决策初点接上各次持有末点；离目标首次不超过 0.65 米后，双向指标都截断。计算最短距离时遍历对方整条截断折线。若空间筛选继续缺证，收尾该几何方向，依据现有训练成功与超时档案准备独立的适应来源设计。

2026-12-06 核对 Alt 与 Godau 原文学术 PDF 的定义和时间重参数章节，并对照 SciPy 作者文档的离散点集距离。此处使用到完整线段的方向性空间距离，另列同决策差与弧长对齐后的航向，不引入轨迹匹配器、规划器或外部代码。 [原论文](https://webspace.science.uu.nl/~kreve101/asci/ag-cfdbt-95.pdf) · [SciPy 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.directed_hausdorff.html)
