# 东界外错位双柱的固定原生零步

继承同一已审条件静态根，在原 Stage 参考车体上只将东界扩至 9 米，并按固定顺序分别平移十号与九号圆柱。两次世界碰撞树更新保持圆柱尺寸、接触掩码、真实积分、局部观测结构和原终止语义。两角色分别锁场景、积分、首包、真实朝向、目标和零时钟。 [固定根](../east_extension_alternating_cylinders/ROOT.json) · [静态结果](../east_extension_alternating_cylinders/FINDINGS.md)

正式初态须无障碍接触，完整车体在场界内，底盘与七轴符合原高度域，48 束实测回波与独立几何首返回相符，目标和 120 维首包复核。固定根须与许可旧模型、积分及验收身份分离。要求左柱起步时至少一束在相对方位 15° 至 115° 返回，实测距离 ≤2.20 米。各角色用独立的三个 scratch 数据一个验四轮支持、两个验平移圆柱的真实接触，保持正式状态与时钟。任一字段不合格即保留原证据收尾，合格才另行登记 T501／T786 冻结端点。 [西界工厂](../west_extension_reset_contract/FINDINGS.md) · [南界原生核验](../south_extension_rect8_eastbound_zero_step/FINDINGS.md) · [姿态域](../arm_drive_height_domain/FINDINGS.md)

2026-12-07 核查 MuJoCo 3.9.0 的几何射线、碰撞和零时间前向。主算以原生射线函数核首返回，冷审解析求交，两个角色独立复核场界和四元数姿态。BARN 作者基准仅提供场景间测试设计参照。 [MuJoCo](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [BARN](https://www.cs.utexas.edu/~xiao/Research/BARN/BARN.html)

CPU14／15 单核单线程 CPU-only，含 SMT 连续隔离 30 秒、合计 8 GiB 零 Swap。准入 120 秒，主冷各 85 秒，总科学墙钟 240 秒，备份 150 秒，新增 2 MiB，单件 192 KiB。每角色一次固定原生重置、三个 scratch 前向，零完整回合、真实物理、策略前向、采样、优化或验收。
