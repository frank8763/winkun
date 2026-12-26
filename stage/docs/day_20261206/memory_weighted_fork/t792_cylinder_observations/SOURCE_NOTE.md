# 射束匹配的文献与实现边界

2026-12-07 登记后复核 MuJoCo 3.3.3 射线 API、Borenstein 和 Koren 1991 年原文第 II 节、Fox 等 1996 年 IROS 原文摘要和第 2 节，以及 Simchowitz 等 2025 年 COLT 正式摘要。原八号柱合同的射束定义和匹配容差已用于本次登记，补充核对用于解释结果。 [八号柱合同](../southwest_cylinder_control_window/PROTOCOL.md) · [MuJoCo 3.3.3](https://mujoco.readthedocs.io/en/3.3.3/APIreference/APIfunctions.html#mju-raygeom) · [VFH 原文](https://public.websites.umich.edu/~ykoren/uploads/The_Vector_Field_HistogramuFast_Obstacle_Avoidance.pdf#page=1) · [DWA 原文](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1996_1/fox_dieter_1996_1.pdf#page=1) · [连续控制反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

MuJoCo 的射线距离定义支持用既有观测核最近命中。VFH 用测距更新局部占据表达，并指出遮挡及传感方向的限制。DWA 将速度和刹停能力纳入动作准入，两者支持把感知可见性与动态可避让性作为不同的测量问题。COLT 摘要中的连续控制反例也说明局部误差与闭环误差可能相差很大。本块沿用现有 120 维观测的 48 条距离读数，对同一 Stage 车辆、场景、时钟及两个已存闭环结局做传感器归因。
