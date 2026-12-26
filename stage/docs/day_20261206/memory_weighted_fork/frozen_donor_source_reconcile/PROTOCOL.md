# 八项训练来源的冻结 T786 端点核账

固定八处 Stage 训练专用记录 T831、T837、T847、T864、T865、T866、T884、T886。逐条按原训练角色、执行模式、冻结策略、积分、首包、场景、目标、时钟及原生终局核对。读取主审各自的 JSON 终局、训练输入合同、执行账及远端恢复索引。轨迹只核索引中原件路径和 SHA256，读取范围不包含轨迹、封存原件、混合压缩包、评估观测或策略权重。只用 T837 原登记补足该表缺失的策略指纹。 [原来源核账](../pair_ingestion_preflight/NEXT.md) · [固定短目标原登记](../../t837_deterministic_donor_goal/PROTOCOL.md)

确定性安全臂优先核三处已审 T501 对照，即窄／斜向短目标、T792 窄布局旧根。短目标以同一 T786 原件 SHA 和任务相合为准，旧根以 T792 原名义终局、积分、场景、目标及原 T786 物理步相合为准。若存在未配对条目，只标记下一块资格，不产生新实验回合。保留随机采样、超时、碰撞、场界及缺测各标志。记录同行为模式、重置控制和共享目标的关系，附加布局不独立计入短目标训练家族。 [窄布局配对](../short_goal_control/FINDINGS.md) · [斜向配对](../off_axis_short_goal_endpoint/FINDINGS.md) · [旧根名义与带噪声配对](../t792_archive_qualification_recovery/FINDINGS.md)

2026-12-07 登记前查 Cobbe 等 ICML 2020 正式摘要和论文 §2、§4 的训练与测试关卡分工，并查 Roberts 等 2017 论文摘要及分组外推讨论。前者是多关卡泛化基准，后者同时提示跨组和跨分布外推是不同估计目标。本块沿用 Stage 已固定的训练家族和独立验收，按既有回合溯源，取证只涉及元数据。 [Procgen 原文](https://proceedings.mlr.press/v119/cobbe20a.html) · [分组外推原文](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file#page=1)

主审各 65 秒，初等 100 秒，科学外层 380 秒，备份读回 130 秒，新增 2 MiB，单件 256 KiB。零初始化、完整原生、物理、前向、采样、更新和验收。CPU14 单线程 CPU-only、SMT 连续隔离 30 秒、8 GiB 零 Swap，原磁盘与空闲量限制。身份、模式、终局或预算失败时保留记录并收尾。新增端点与完整配对仍按原阶段门。 [阶段门](../reverse_qualification/NEXT.md)
