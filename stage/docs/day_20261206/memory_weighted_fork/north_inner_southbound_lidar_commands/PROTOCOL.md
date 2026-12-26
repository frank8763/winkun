# 南向两档案的激光、转向范围与横向偏移

只读取已有两端点的两条独审训练原件，用同一 21 障碍底表逐决策复算 48 束首返回。射线沿原 0.48 米前置、0.36 米世界高度、6 米量程。原观测与重建距离在 2 微米内才注明障碍身份，未吻合的保留缺项。按相对航向把正前方和两侧分开，独审解析长方体与圆柱交点，主算用 MuJoCo 3.9 的几何射线接口。静态障碍集合只用于离线归因。 [原生首包](../north_inner_southbound_zero_step/FINDINGS.md) · [已审碰撞](../north_inner_southbound_contacts/FINDINGS.md) · [射线实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c) · [API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mju-raygeom)

记录各已访问真实历史的冻结双分支归一化实际命令范围。以 1.00、0.75、0.50、0.35 米四个固定阈值描述右侧已验证北墙回波，报告首次跨阈值及后续东向和西向转向命令数。对同一历史，固定凸组合的转向坐标范围就是两端之间。相对正南的正转向初始指东，归一化命令与实际航向分别记录。另记录首次西偏 0.10 与 0.30 米的决策。小的同历史命令差不限定任意长的闭环状态差，也不说明候选必须同终局。已核两回合碰撞作为反证，禁止重试该根。 [实际终局](../north_inner_southbound_endpoints/FINDINGS.md) · [连续动作闭环误差研究](https://proceedings.mlr.press/v291/simchowitz25a.html)

零完整回合、物理、初始化、前向、采样、优化器与验收。主算冷审 CPU14／15 各单线程 CPU-only，含 SMT 物理核隔离连续 30 秒，入场等待至多 120 秒，角色上限 85 秒，总科学截止 230 秒，远端逐成员读回另限 150 秒。服务合计 8 GiB、零 Swap，新增 2 MiB、单件 256 KiB，保留原盘限、实际消耗和缺测。
