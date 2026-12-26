# 北墙东侧南向训练候选的原生零步核验

沿用通过静态独审的唯一重置和目标。主审各一次 Stage 工厂初始化，仅使用训练角色。核实际完整积分、场景指纹、起点、目标、零时钟、预定步限、120 维首包与动作历史，从 34 个存档积分和 26 个旧验收角色元数据排重。实际 26 项首姿态几何的 XY 外包须落在静态扫掠矩形内。核无初始接触。48 束首包各用 MuJoCo 射线和独立解析交点核对，误差限 2 微米，预锁两束必须匹配左侧四号柱和右侧北墙。任何项失败即按原根收尾。 [静态独审](../north_inner_southbound_audit_recovery/FINDINGS.md) · [既有零步方法](../northeast_cluster_zero_step/PROTOCOL.md) · [MuJoCo 射线 API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mju-raygeom)

CPU14／15 主审分别单线程 CPU-only、含 SMT 连续 30 秒物理核隔离，入场最多 120 秒，各角色 80 秒，科学总上限 225 秒。内存合计 8 GiB、零 Swap，新增 2 MiB、单件 192 KiB、备份逐件读回另留 150 秒。零完整导航回合、物理步、策略前向、优化器和验收。通过只完成训练场景入场资格。
