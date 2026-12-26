# 西南八号圆柱两条安全轨迹的近距控制窗口

只取两条已审确定性整回合原件。重复核它们共享的首包、场景、积分和目标，以及每条实际动作逐位等于当时同历史端点建议的对应臂。以同场景已审八号圆柱几何和原 48 射束实际测距为准，从整个观测扇区认定解析交点与实测首返回在 2 微米内匹配的射束。固定报告首个匹配、首个严格低于 1.00 米、最短及最后匹配。每个匹配决策取最短圆柱首返回。只在严格低于 1.00 米的真实匹配决策计入近距窗口，并列报告缺测。 [原两端点](../southwest_cylinder_endpoints/FINDINGS.md) · [原身份](../southwest_cylinder_identity/FINDINGS.md)

用该窗口的两冻结端点建议计算 T786 相对 T501 的同历史驱动及转向差，报告两轴归一化最大绝对差及 RMS、按已审严格映射得到的后轮与中心转向请求跨度、两端同时满驱动的次数、T786 减速及加速请求的次数。只把这些量作为实际观测历史上的请求差。另核共同近距决策的真实平面及航向差和全轨迹参考点到圆柱表面的最小折线距离，避免将参考点距离等同实际车体净空。主算 MuJoCo 解析几何射线与数组运算，冷审用独立解析圆柱求交与标量算术。两臂都已安全到达，完整终局不重跑。 [已审命令映射](../center_gap_mixture_range/PROTOCOL.md) · [阶段门](../reverse_qualification/NEXT.md)

2026-12-07 复核 MuJoCo 原生几何射线定义、Fox 等近距控制的速度与可刹停前提，以及 Simchowitz 等闭环控制反例的正式摘要。采用 Stage 本地传感器、车体和执行映射的回溯诊断。未移植速度规划、外部规划器或任何第三方控制接口。 [几何射线](https://mujoco.readthedocs.io/en/3.3.3/APIreference/APIfunctions.html#mju-raygeom) · [近距控制原文](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1996_1/fox_dieter_1996_1.pdf#page=4) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

零完整原生、物理、前向、采样和优化器。主审各 80 秒，初等 120 秒、外层 470 秒、备份读回 130 秒。新增 2 MiB，单件上限 256 KiB。CPU14 单线程 CPU-only，含 SMT 整核隔离连续 30 秒，8 GiB 零 Swap、盘限不变。预算耗尽或身份不符时保留实际记录并收尾。
