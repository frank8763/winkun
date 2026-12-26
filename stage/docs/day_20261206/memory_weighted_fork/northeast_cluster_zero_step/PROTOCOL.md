# 东北固定训练根的原生零步资格

只复用已审固定根、窄场地及目标，设原生时限 34,697 步用于身份锁定。主算和冷审各建立一次零步会话，核实际姿态、目标、场景 21 项、完整积分哈希、120 维首包、原生零时钟和场地接触。积分须区别于原 34 条训练轨迹及原许可验收身份。早期验收仅对照身份元数据。 [全场地静态资格](../northeast_cluster_full_clearance/FINDINGS.md) · [原固定根](../northeast_cluster_turn_static/ROOT.json)

对实际零步车身碰撞几何独立测车体局部平面包络，核是否落在静态模板内；另核包络在初始姿态对 21 个障碍和场界的净空下界，要求严格为正。首包激光与实际传感器入口逐位一致。主算用 MuJoCo 单几何体射线，冷审用已核的圆柱与矩形解析求交，逐束比较原 48 束的首返回与限幅值。距离残差在 2 微米以内且至少有矩形 5 或其相邻圆柱群的首返回才通过这项资格。未归因束逐项保留。该包络只覆盖静止车体，真实运动、转向响应和终局由后续独立实验裁定。 [原生包络口径](../south_inner_passage_footprint/FINDINGS.md) · [射线函数](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#ray-casting) · [解析求交对照](../north_suffix_ray_transition/FINDINGS.md)

2026-12-07 核对 MuJoCo 射线的最近表面、无命中语义及其位姿依赖，并复核连续运动中离散采样会漏接触的适用限制。使用本地既有装配与观测入口，不加控制器或外部代码。 [MuJoCo 官方接口](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html) · [连续检测原文](https://gamma-web.iacs.umd.edu/papers/documents/articles/2009/tang09.pdf)

主算、冷审各 75 秒和一次零步初始化，分别入场最多等待 120 秒，科学总限 450 秒，备份读回另限 150 秒。CPU14 单线程 CPU-only，SMT 整核连续隔离 30 秒，8 GiB 零 Swap。新增运行盘 2 MiB，单件 192 KiB，沿用 Stage 全局盘限。零完整回合、物理步、前向、采样、优化器、验收。任一身份、净空或首包资格失败即关闭。
