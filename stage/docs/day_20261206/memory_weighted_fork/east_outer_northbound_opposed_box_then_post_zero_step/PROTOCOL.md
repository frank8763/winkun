# 东侧外带北向固定左箱右柱原生零步

采用已独审并远端逐成员读回的唯一训练根。冻结世界坐标、重置、目标、种子 202612099120 和训练谱系。保持 0.002 秒物理步、100 步控制周期、34,697 步上限及 x∈[−7,9]、y∈[−10,7] 的场界。每角色最多一次初始化。原生回合、物理步、模型前向、采样、学习及验收限零。复用原 Stage 车辆与单一执行出口，零步期间没有执行命令。 [固定根](../east_outer_northbound_opposed_box_then_post/ROOT.json) · [静态原件读回](../east_outer_northbound_opposed_box_then_post/BACKUP_READBACK_RECEIPT.json)

两角色核同一实际初态、目标、场景与积分哈希排重、实位姿、零初接触、四轮支持和已审姿态域。核 26 件实际身体包络至场界至少 0.30 米，执行四边正反判据，核四号左箱和四号右柱的世界形状、碰撞树叶、接触探针和右柱至东界静态下界 0.015999 米。锁原 120 维首包、0.48 米前置且高 0.36 米的真实原点和 48 束。全部原生量程与静态首探相差至多 2 微米，左箱第 36 束约 1.315764 米，右柱在起点右侧 15–80 度及 2.20 米门内没有合格首返回。主算用 MuJoCo 几何函数，冷审用解析求交及原生独立重建。验收只读 26 项身份元数据用于排重。 [已审两障碍模板](../southeast_same_side_box_post_eastbound_zero_step/PROTOCOL.md)

复核 MuJoCo 3.9.0 的计算流程及碰撞树说明，状态重建使用不积分的 `mj_forward`，禁用三类 `mj_step` 入口。重置后的量程与碰撞树分别取证。论文中的 CAPs 使用图像和动作序列预测机器人运动后果，本块保留零步结论和运动后果之间的证据边界。 [MuJoCo 3.9.0 API](https://mujoco.readthedocs.io/en/3.9.0/APIreference/APIfunctions.html) · [碰撞计算流程](https://mujoco.readthedocs.io/en/3.9.0/computation/) · [CAPs 作者论文](https://proceedings.mlr.press/v87/kahn18a.html)

CPU14／15 属不同完整物理核，各一逻辑线程、单线程、CPU-only 和独享目录。准入 120 秒且含 SMT 连续隔离 30 秒，主算与冷审各限 85 秒，总限 240 秒。运行中持续守卫，重叠暂停自己的角色，超出截止即收尾。块合计 8 GiB、零 Swap、空盘大于 40 GiB、runs 硬限 9.95 GiB 并保留 128 MiB。新增与归档分别限 2 MiB，单件 192 KiB。两角色原始结果和首包积分逐字节一致并全部过门，再经 40 秒准入及 150 秒限额逐成员读回备份。失败保留并收尾。
