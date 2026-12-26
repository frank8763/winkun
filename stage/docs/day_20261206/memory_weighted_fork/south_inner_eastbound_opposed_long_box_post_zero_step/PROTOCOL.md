# 南侧纵箱对侧圆柱原生零步核验

只固定静态已通过的南侧中心根和同一世界变换。实际启动前须核其已审原件及备份索引。两个独立角色各一次同样的零步初始化，以原生方式平移八号箱和八号圆柱并更新两个碰撞树叶及其祖先。比较完整原积分、原场景及新场景哈希、两形状平移、轮地支持、正接触探针、无初始障碍接触、真实初始姿态、域约束和四侧场界。原生目标首包 120 维，原实测 48 束均与解析和模拟射线共核。早见第 37 与第 12 束应分别首见左箱与右柱，距离与静态预测误差至多 2 微米。训练来源仍由原档与静态门约束，当前不调用 Actor、不取外部路线、不推进时间。 [固定根](../south_inner_eastbound_opposed_long_box_post/ROOT.json) · [静态通过](../south_inner_eastbound_opposed_long_box_post/FINDINGS.md)

2026-12-08 查 MuJoCo 整积分状态、重置后无步进前向和碰撞检测作者实现。采用原版本与本机架构，分别保留时间、姿态、完整积分及观测，均不能从近似位姿或首包倒代。无接触的首包只支持重置资格。 [积分状态](https://mujoco.readthedocs.io/en/stable/computation/index.html#the-state) · [前向与步进](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html) · [碰撞树实现](https://raw.githubusercontent.com/google-deepmind/mujoco/main/src/engine/engine_collision_driver.c)

CPU 14／15 各独立完整物理核一逻辑线程、单线程、CPU-only、独享目录。含 SMT 连续物理隔离 30 秒，重叠只暂停本块角色。准入 120 秒，单角色 85 秒并行，总限 240 秒，8 GiB、零 Swap、盘余 >40 GiB、runs 9.95 GiB 加 128 MiB 预留。块新增及原件归档上限 2 MiB，科学单文件 192 KiB。零原生闭环、物理步、前向、采样和学习。保留首包、姿态、积分和实际失败，主冷结果逐字节一致后备份准入 40 秒、逐件及索引读回 150 秒。只有本块资格与读回均过才另立固定端点合同。
