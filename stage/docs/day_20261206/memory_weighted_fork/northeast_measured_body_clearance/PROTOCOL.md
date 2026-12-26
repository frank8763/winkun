# 东北固定弧线的实测刚性车体包络

只核已关闭东北根的原 73 个姿态，固定窄场景、原起终点与后轴圆弧。用两次零步独审共有的车体局部包络，向外取整至 1 纳米，保守复算原 21 障碍与场界。矩形障碍用分离轴与外接框两种下界，圆柱用圆心至局部包络矩形距离减半径。沿用最近采样点平移量加最远角点旋转量的运动界。主算用轴投影半径和向量运算，冷审用顶点投影及标量钳位。与原模板的全域下界逐项对照，记录最大减量、最小下界及采样包络重叠。 [已审零步](../northeast_cluster_zero_step_readback/FINDINGS.md) · [原全场地复核](../northeast_cluster_full_clearance/FINDINGS.md)

只读核运行时的两个前轮转向执行器写入口与已审转角上限。静止包络随车身刚性转动，前轮关节相对车身的转动仍需要单独的占据界，缺项保留。当前结果供诊断，原零步门及关闭判定保留。2026-12-07 查 MuJoCo 关于 hinge、actuator 与几何局部坐标的正式说明，并查 LaValle §5.3.4 连续路径位移界和 Eberly 的投影原文。未移植外部软件，未运行仿真或导航策略。 [MuJoCo 模型格式](https://mujoco.readthedocs.io/en/latest/XMLreference.html#body-joint) · [刚体位移界](https://lavalle.pl/planning/ch5.pdf#page=17) · [分离轴](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf)

主算、冷审各 65 秒，各自最多等待隔离 120 秒，科学总限 420 秒，备份读回限 150 秒。CPU14 单线程 CPU-only、SMT 整核连续隔离 30 秒、8 GiB 零 Swap。新增运行盘 1 MiB、单件 192 KiB、沿用全局盘限。零初始化、原生回合、物理、模型前向、采样、优化器和验收。完成锁定表或遇输入不符、隔离及科学截止即收尾。
