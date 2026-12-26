# 独立训练来源的静态几何底表

固定复用北墙向东已登记的训练重置，只由 Stage 工厂初始化一次。核对该底盘初始化、首观测、目标和场景与原零步记录逐位一致。记录实际静态矩形、圆柱的几何名称、世界坐标、尺寸和方向。主算从正向计算后的原生几何位置读数，冷审从世界刚体的模型参数独立核对。底表再结合已审车辆半径与局部 LiDAR 可见性，用来锁定一个不同于沿墙或原场地邻近重置的新训练来源。 [原训练合同](../reverse_qualification/PROTOCOL.md) · [车辆转向几何](../terminal_geometry/FINDINGS.md) · [来源准入](../archived_prefix_ingestion/NEXT.md)

分拆几何准备和两端点实测，让场景和重置能够在读取候选输出前锁定。侧向条件接近的旧摆放继续按原家族计数。当前固定圆柱的斜向扰动在原训练短目标的既有 T501 历史中没有改变 LiDAR 首返回，故后续来源应明确检验直接可见的几何差异。MuJoCo 官方接口区分不积分的正向计算与步进。LaValle 的后轴几何只用于尺度选择，Procgen 的摘要提供独立场景拆分的背景。 [既有感知反例](../off_axis_short_goal_screen/FINDINGS.md) · [MuJoCo API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [低速转弯几何](https://lavalle.pl/planning/node658.html) · [Procgen 原文](https://proceedings.mlr.press/v119/cobbe20a.html)

主算和冷审各一次静态初始化、各 95 秒，初等 120 秒，总墙钟 480 秒，备份读回 120 秒。新增 2 MiB、单件 256 KiB。CPU14 单线程 CPU-only、连续 30 秒 SMT 物理核隔离、8 GiB 零 Swap，沿用磁盘上限。零新原生回合、物理步、Actor 调用或优化器。任何身份不符即按固定合同停止，保留实际记录。新起终点和场景几何另锁，再独立登记零步身份及后续各端点的有限预算。
