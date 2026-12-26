# 中央开口固定减驱动的严格原生映射恢复

首入口已按原合同结束并归档。4,300 步恢复前缀完成，唯一替代持有从未开始。原因是将底层参考环境的公式用于 Stage 严格原生执行层，严格层对驱动采用平方映射、前轮角度与第二坐标线性对应。唯一恢复保留第 43 决策与原 100 步窗口，以 float32 最接近的半轮速指令执行，实际轮速相对原值的比例误差须至多 5e−8，舵角设定逐位保持。原生对象的映射在重放任何物理步之前核验，必须与严格执行层的独立标量计算一致。 [首入口结论](../center_gap_drive_hold/FINDINGS.md) · [原合同](../center_gap_drive_hold/PROTOCOL.md)

主算和独审将首入口部分档与原完整 T786 的前 43 持有逐项核对。恢复的实测第 43 决策完整积分必须逐位等于首入口保留的积分。只有该检查通过，替代响应才具备本地机制资格。先复用原始前缀档进行冷审；为精确重建全部原生观测历史，只在新角色中执行这一次有限前缀。完整原碰撞回合及原失败均保留。独审零物理。

预算为原失败 4,300 步、唯一恢复至多 4,400 步，合计上限 8,700 步，合计至多一次替代持有、零完整回合、前向、采样或优化器。恢复单独主算 150 秒、冷审 90 秒、初等 120 秒、外层 480 秒、备份逐成员读回 130 秒，新增 2 MiB、单件 900 KiB。CPU14 单线程 CPU-only、含 SMT 整核连续隔离 30 秒、8 GiB、零 Swap 和现有盘限。任何分支再次失败即保留并结束。

2026-12-07 核 MuJoCo 作者原生执行代码、动态窗口作者稿和已锁定的 Stage 严格执行实现。研究范围是模拟器内一次同状态的纵向控制响应。 [MuJoCo](https://github.com/google-deepmind/mujoco/blob/3.3.3/src/engine/engine_forward.c) · [动态窗口](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1996_1/fox_dieter_1996_1.pdf) · [Stage 严格映射](../../../../runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_strict_mujoco_env.py)
