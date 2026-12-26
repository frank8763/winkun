# 西北安全端点与北墙西向路线的谱系筛查

固定读取西北 `train_weight_new_northwest` 的阶段 1 完整 T786 成功档案，以及 `train_endpoint_north_turn` 的两条完整冻结端点。源均为独立于开发和留出的训练登记。同场景但起终点谱系不同，原近邻备注需要实际通行证据才能解除。核对零步积分、首包、目标、种子、原生时钟及完整终局。西北整回合实际动作须与存档 T786 输出逐位相等。 [原资格总表](../endpoint_family_census/FINDINGS.md) · [原近邻备注](../west_northbound_endpoint_control/PROTOCOL.md) · [固定北墙结果](../endpoint_qualification/FINDINGS.md)

预先锁定原窄布局 `real_rect_obs_0` 的北端，北墙见证的关键区间从既有首次分离超过 5 厘米的第 60 决策至 T786 接触的最后持有末点。只在北墙成功 T501 档案中按决策折线核参考点能否从东向西越过墙轴且经过墙北端。报告 T786 终点距各静态障碍，最近项作为可能的几何接触归属，原接触标志沿用原生档。西北须全程在墙轴以西，对该墙的参考点折线净空下界至少 0.65 米，且对北墙两臂锁定区间的折线距离下界也至少 0.65 米。0.65 米沿用 Stage 已登记参考点净空筛查尺度。折线下界以到静态形状或另一折线的逐点距离减去相邻最大半段长。只有这些条件与独立起终点谱系同时成立，才为唯一 T501 完整缺臂准备新登记。原生执行前仍要刷新重复和删失检查。 [原静态底表](../training_geometry_inventory/FINDINGS.md) · [参考点筛查尺度](../right_side_approach_identity/PROTOCOL.md)

主算用向量点至线段，独审用逐段标量投影，并读取既有几何及动作的冷审摘要。相关证据只支持训练家族和通道判定。初等 120 秒，主审各 80 秒，科学外层 470 秒，备份及完整读回 130 秒，新增 1 MiB、单件 128 KiB，新增原生、物理、前向或更新均为零。CPU14 单线程 CPU-only、物理核含 SMT 连续隔离 30 秒、8 GiB 零 Swap、沿用现有盘限。

2026-12-07 复核 Bhattacharya 等路径类别依赖共同起终点的定义，以及 MuJoCo 3.3.3 文档和作者 `mj_collision` 实现对状态接触的处理。此处检验不同起终点档案是否使用相同墙端通道，现场接触身份仅在原生记录支持时成立。没有规划器、拓扑搜索或在线几何输入。 [路径类别原文](https://www.lehigh.edu/~sub216/local-files/topology_AURO_author_version_57596.pdf#page=1) · [MuJoCo 接触计算](https://mujoco.readthedocs.io/en/3.3.3/computation/index.html#collision-detection) · [作者接触实现](https://github.com/google-deepmind/mujoco/blob/3.3.3/src/engine/engine_collision_driver.c)
