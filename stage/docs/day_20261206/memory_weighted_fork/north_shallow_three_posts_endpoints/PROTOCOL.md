# 北侧浅斜三柱固定双端点

静态和原生零步两块全原件及索引读回后，T501 与 T786 各跑一次。使用锁定根、种子、场景、三柱布局和原始权重。两臂均须匹配已存 203 元素初积分、120 维首包、正式姿态及四条历史。单个 Actor、原局部观测与单一执行出口。全程各自固定端点，0.002 秒物理步和 100 步持有，每臂至多 34,697 步，合计至多 69,394 步。零优化器、采样及验收。 [静态读回](../north_shallow_three_posts_static/BACKUP_READBACK_RECEIPT.json) · [零步读回](../north_shallow_three_posts_zero_step/BACKUP_READBACK_RECEIPT.json)

逐物理步核既有姿态域、场界、碰撞一致性及终止旗标。首个超域或场界越界行政截停。区分到达、碰撞、超时、越界、姿态超域和缺测。独审角色分别复算两臂全部命令、计步、姿态域及终止口径。仅完整安全到达与完整碰撞或超时的对照计入异终局资格。记录最近目标距、对应目标偏角、0.65 米首入和 0.15 米退离及恢复。该只读描述不参与资格。通过与失败均保存，八持有另立。本块结束后根关闭并保存待排重轨迹。完整终局或工程缺测均不重跑。心跳保持停止。

CPU14/15 各单核单线程、CPU-only、连续 30 秒 SMT 隔离、8 GiB 零 Swap、现行磁盘门。准入 120 秒，角色各 370 秒，科学总限 520 秒，原件和归档 18 MiB、单件 8 MiB。第二卷读回准入 40 秒，逐件和索引读回 150 秒。备份故障只恢复传输。

第 11 格两臂过墙后均未到达，本块检验三柱根的完整端点终局。Ross 等展示了闭环决策会改变后续观测，TaSIL 的轨迹接近结论依赖特定稳定性条件，本块沿用原生终局和已执行命令。采用 MuJoCo 3.9.0 已核时钟和状态接口。 [第 11 格反例](../north_rank11_wall/endpoints/FINDINGS.md) · [DAgger 论文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [TaSIL 定义与适用条件](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=4) · [MuJoCo 3.9.0 实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c)
