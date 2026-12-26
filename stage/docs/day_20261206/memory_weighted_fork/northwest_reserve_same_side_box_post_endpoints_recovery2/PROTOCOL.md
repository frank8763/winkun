# 西北余量带箱后柱的两冻结端点

静态与原生零步原件均已完成独审和逐件读回。按其固定零步身份，从完全相同的原生积分与首个 120 维观测、同一目标、种子及 0.002 秒物理时钟，各跑一次 T501 与 T786。沿用每 100 个物理步持有一条命令的同一 Stage Actor 执行出口。原几何、场界、姿态域和两个策略均冻结。每条 34,697 步上限，首次安全到达、原生碰撞和时限为完整终局。越界、姿态超域、接触旗标不符或缺测按原停止规则单列，保留部分与全部原件。无追加回合与接受测试。只有安全到达对完整碰撞或超时计异终局，优先 T501 未到达而 T786 安全到达。 [静态认证](../northwest_reserve_same_side_box_post/FINDINGS.md) · [零步认证](../northwest_reserve_same_side_box_post_zero_step/FINDINGS.md)

两颗核各采一臂再分别从两原冻结策略逐条复核全部实际命令、原生计费、每步姿态、场界、接触标志及终局，复核物理零步。记录首条分歧、共同前缀和最近及终局目标距离，保留逐步原件和完整终局。额外描述量不用于选回合或更改资格。2026-12-08 核阅 COLT 2025 的连续控制闭环误差反例摘要及 MuJoCo 3.9.0 的原生前向实现。原窄布局和箱柱回波相似性只用于建立先验，结果由原生执行验证。 [连续闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [MuJoCo 前向](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c)

CPU 14／15 是两个完整物理核，各用单一逻辑 CPU 与单线程、CPU-only、独享目录。含 SMT 连续隔离 30 秒后准入。物理核重叠只暂停本 Stage 角色，重新通过隔离后继续，按原绝对截止收尾。准入 120 秒，每角色含执行与冷复算 370 秒，科学总墙钟 520 秒。最多 2 回合、69,394 物理步、0 采样和学习。合计 8 GiB、零 Swap、盘余大于 40 GiB、runs 9.95 GiB 加 128 MiB、块新增 18 MiB、单件 8 MiB。原件及恢复索引逐成员读回，准入 40 秒、传输与读回 150 秒。任一停止条件保留原件并收尾。

Recovery2 uses same zero-step inputs and the original 69,394-physics-step cap. It records the prior admission failure and creates no additional seed or task.
