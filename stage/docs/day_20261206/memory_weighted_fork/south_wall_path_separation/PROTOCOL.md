# 南侧沿墙东行的训练轨迹与静态净空

固定 `train_endpoint_south_approach` 的 T501、T786 两条已有安全整回合，以及原窄布局 21 项静态障碍独审底表。源根起点为 (−0.76, −5.85) 米，目标为 (4.83, −5.60) 米，与唯一合格的北墙西向家族属于不同训练谱系。两臂已经安全到达，已存结果用于离线几何筛选。 [原根清单](../endpoint_qualification/ROOTS.json) · [两端点结果](../endpoint_qualification/FINDINGS.md) · [静态底表](../training_geometry_inventory/FINDINGS.md)

沿用西侧合同的 0.65 米截止、5 厘米和连续 8 个决策点三个既有参数。从首次持有的起点连接各持有末点，目标距首次不超过 0.65 米之前保留原采样。双向计算到对方整条折线的最短平面距离，另报同决策位置差。优先资格方向为 T501 的既有轨迹到 T786 折线，只有该方向达到预声明距离和长度才准备单一场地几何的零步合同。计算两条折线参考点到原障碍以及 ±7 米边界的最小净空，并用每条线段半长扣减两个端点的最小净空，给出该折线上的保守下界。保守下界只覆盖记录的参考点折线，车身扫掠、连续原生物理和不同感知下的闭环轨迹须分别验证。本块不改布局或生成终局。 [原西侧合同](../west_flank_path_separation/PROTOCOL.md)

核源哈希、场景、初始积分、首包、目标、逐持有端点、权重、计步和唯一终局。主算复用已审向量线段投影和障碍净空，冷审使用逐段距离与独立标量圆柱、矩形距离。锁定初等 120 秒、主审各 80 秒、科学外层 470 秒、备份读回 130 秒、1 MiB 新原件、单件 128 KiB。新增原生、物理、初始化、前向、采样和更新均为零。CPU14 单线程 CPU-only、包含 SMT 的物理核连续隔离 30 秒、8 GiB 零 Swap、现行磁盘准入。

2026-12-07 复核 Alt 与 Godau 原文的时间参数差异、SciPy 点集距离实现所用定义及 MuJoCo 3.3 计算文档的实体接触逻辑。这里只用 Stage 已核符号距离和到线段的投影，避免把同时间位置差当通行空间差，也避免把参考点折线净空当原生接触判定。 [Alt 与 Godau](https://webspace.science.uu.nl/~kreve101/asci/ag-cfdbt-95.pdf#page=8) · [SciPy 距离文档与源码入口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.directed_hausdorff.html) · [MuJoCo 接触计算](https://mujoco.readthedocs.io/en/3.3.0/computation/index.html#collision-detection)
