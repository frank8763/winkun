# 西北余量带箱后柱的原生零步资格

复用已审固定根的五号箱、十号柱、种子、起终点、场界和时钟。只在零步重置移动两障碍，保留其形状姿态掩码及其余世界几何。两个角色各独立初始化一次，核原始场景、移动后世界和两碰撞树叶、正接触探针、四轮支撑、初态无碰撞、首包、完整积分、姿态域和全车场界。使用原前置原点及 48 束核起点先见箱，柱不出现在同一 2.20 米内左扇区。确认固定四侧出界检查、训练身份和 26 项验收身份元数据排重。各自产生一致的科学结果。静态逐件远端读回是本登记输入。 [固定几何](../northwest_reserve_same_side_box_post/ROOT.json) · [原静态结论](../northwest_reserve_same_side_box_post/FINDINGS.md) · [成熟零步合同](../southeast_same_side_box_post_eastbound_zero_step/PROTOCOL.md)

2026-12-08 复用同一套 MuJoCo 3.9.0 盒形及圆柱射线实现、原已审碰撞树修改方法和固定零步重置。只验证当前身份、原生观测与静态假设；闭环表现另测。 [MuJoCo 射线函数](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

两角色各一次初始化、零物理步、前向、采样、优化和验收，原生步进入口封锁。CPU 14／15 各一逻辑线程，两完整物理核，CPU-only、独享目录，含 SMT 连续隔离 30 秒方启动，重叠暂停 Stage。准入 120 秒、主冷各 85 秒、科学总限 240 秒，合计 8 GiB 零 Swap、盘余大于 40 GiB、runs 9.95 GiB 加 128 MiB 余量、本块 2 MiB、单件 192 KiB。备份准入 40 秒、逐成员和索引读回 150 秒。任一门失败即收尾并保留原件。
