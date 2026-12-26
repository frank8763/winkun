# 东北绕侧墙替代目标的独立谱系与零步资格

固定目标为已审东北双超时几何筛查的首个位置，即原 T786 第 396 决策。沿用训练父根的场景、种子、实际姿态、完整初始积分和 40,000 步时钟。新目标继承原东北父谱系。核对既有训练来源登记和已审目标排重清单，北墙西向根必须有不同重置、目标及通行路径。使用北墙既有首个五厘米分离至碰撞的区间，两臂各与东北 T786 原记录离起点 1.30 米后至候选的折线比较，沿用既有 0.65 米独立通道距离下界。场地目标中心必须在场界以内及静态障碍以外。记录实际净空。该来源筛查针对已存轨迹，新目标的路线由之后的自主策略决定。 [候选](../northeast_timeout_goal_support/FINDINGS.md) · [北墙区间定义](../northwest_lineage_screen/PROTOCOL.md)

静态项目全过后，主、审分别在同种子原工厂做原目标与固定新目标两次零步初始化。要求原目标首包逐位匹配旧档；新目标只更改已登记目标字段，实际姿态、积分、场景、无接触、LiDAR、时钟及其余输入逐位保持。新目标相对距离和方位的原生输入用实际姿态另算。原目标及新目标均只做零步。本块任何项目失败即收尾，只保留已得证据。全过才为新目标另登记冻结两策略各一次完整回合。

2026-12-07 复核 W3C PROV 派生关系、Bhattacharya 等对共同起终点路径类别的约束及 MuJoCo 正向计算文档和对应作者实现。本块把目标的派生家族和实走过的参考通道分开记账，用独立零步重置验证物理身份。HER 原作者说明目标影响实际选出的动作，因此终局证据仍须在新目标下采集。 [来源模型](https://www.w3.org/TR/prov-dm/) · [路径类别作者稿](https://www.lehigh.edu/~sub216/local-files/topology_AURO_author_version_57596.pdf) · [MuJoCo 文档](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [MuJoCo 实现](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_forward.c) · [HER 作者稿](https://arxiv.org/pdf/1707.01495)

主、审各至多两次零步初始化，分别 90 秒，初等 120 秒，外层 490 秒，独立备份读回 140 秒，新增 2 MiB、单件 256 KiB。零完整原生、物理步、模型前向、采样或更新。CPU14 单线程 CPU-only、含 SMT 物理核连续隔离 30 秒、8 GiB、零 Swap 和现行磁盘限额。
