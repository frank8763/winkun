# 西北外角矩形固定根的原生零步

锁定已通过静态独审的唯一训练根，复用南扩矩形的零时间碰撞树平移、四轮支持和首包验收方法。只变更已登记的重置、目标、第四矩形位移及北／西边界。两角色从原工厂分别初始化一次，核同一场景、完整积分、120 维首包、目标、控制历史和实际航向。原 48 束逐条核对静态首返回，第 17 束首返回距离与静态相差不超过 2 微米。两角色各两次 scratch 零时间前向，复核地面支持和位移后矩形接触。起始整车场界、碰撞与姿态域须通过。首包和身份须通过训练谱系排重。两角色结果须逐字节一致。

沿用 CPU14／15 单线程、CPU-only、独享目录、含 SMT 连续隔离 30 秒及运行期检查。准入 120 秒、主冷各 85 秒、科学总限 240 秒，块合计 8 GiB、零 Swap，沿用 runs 9.95 GiB 加 128 MiB 预留和空闲盘 >40 GiB。新增 2 MiB、单件 192 KiB，逐成员备份读回 150 秒。两次初始化、四次 scratch 前向、零原生完整回合、物理、策略前向、采样、更新和验收。任一科学门失败保留并关闭。全部通过并读回后，在相同初态锁端点对照。

[固定根](../northwest_corner_box_departure/ROOT.json) · [静态结果](../northwest_corner_box_departure/FINDINGS.md) · [已审零步入口](../southeast_extension_longitudinal_box_zero_step/PROTOCOL.md) · [MuJoCo 零时间前向](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward)
