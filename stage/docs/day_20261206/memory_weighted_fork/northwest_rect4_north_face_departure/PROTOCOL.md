# 西北四号横矩形北侧离障的固定训练源

采用原窄布局。唯一训练根从四号横矩形北侧西端 (-4.45, 4.70) 朝固定目标 (-1.65, 4.95) 起步，初始朝向取二点连线。起终距该矩形北面分别约 1.40、1.65 米。侧向增距沿面发生，关键段固定为矩形北侧从 x=-3.30 至 -2.50 米。四号矩形与其上侧柱群使用真实几何，须验证矩形的有效首返回以免把柱群掠过当成矩形离障。这个机制不同于北墙绕端、西南独立圆柱和先前关闭的西内侧柱群正面左弧。静态分析在候选策略观察前冻结一个起点、目标、朝向和时钟。 [固定根](ROOT.json) · [原布局底表](../training_geometry_inventory/FINDINGS.md) · [北墙对照](../north_wall_exit_geometry_contrast/FINDINGS.md) · [西南对照](../southwest_cylinder_departure/FINDINGS.md) · [既有左弧](../west_inner_cluster_identity/FINDINGS.md)

名义连线只用于静态筛查。从固定车体系全车任意关节角矩形枚举四角，按锁定朝向旋转，以起终矩形的联合轴对齐框覆盖整条名义平移，核 21 障碍和场界，扣 1 厘米仍须有正余量。用 65 等距参考点扣半步长，连续参考线到障碍应至少 0.30 米，目标中心至少 0.50 米。关键段同侧、在北面投影内且北向间距至少增加 5 厘米。按原激光扇区和安装位置核完整障碍首返回，在关键段 5 个固定几何检查点至少一处确认的四号矩形右侧首返回介于 0.80 至 1.80 米。主算调用 MuJoCo 原生几何射线，冷审用矩形和圆柱解析求交。 [真实车体外包](../vehicle_articulated_bounds/FINDINGS.md) · [实际臂高与姿态证据](../north_inner_southbound_endpoints/FINDINGS.md)

复用此前南向静态准入的 34 条许可训练原件，另加南向新两臂。关键段 65 点至每条存档折线的距离扣半步长，最小须至少 0.65 米。与原候选清单起点和目标分别至少相距 0.65 米。26 个早期验收根只读原角色元数据，排除同源与双近邻，原开发和留出角色沿用。任何门失败按本根关闭。通过只登记随后原生零步检查的资格。实际整回合和同前缀资格按原分工单列。 [既有排重合同](../north_inner_southbound/PROTOCOL.md) · [反向资格门](../reverse_qualification/NEXT.md)

2026-12-07 核 LaValle 第 5 章路径段检查及平移距离界、MuJoCo 3.9 的原生求交及接触定义、Procgen 正式摘要的独立场景拆分，以及 Simchowitz 等的连续控制闭环反例。只采用离线保守几何，实际策略保持原局部观测和单一执行出口。静态准入无法判定实际转向和安全终局。 [距离界](https://msl.cs.uiuc.edu/~lavalle/planning/book.pdf#page=116) · [原生接口](https://mujoco.readthedocs.io/en/3.9.0/APIreference/APIfunctions.html#mju-raygeom) · [训练与验收拆分](https://proceedings.mlr.press/v119/cobbe20a.html) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU14／15 各一单线程 CPU-only 主、冷审，含 SMT 连续隔离 30 秒，准入等待至多 120 秒，角色各 80 秒，科学墙钟 230 秒。8 GiB 共享、零 Swap，增量 2 MiB、单件 192 KiB、远端成员及索引读回 150 秒。零新增初始化、原生回合、物理、前向、采样、更新及验收。截止或条件不符，保留现有原件及缺项。
