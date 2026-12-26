# 南侧内带纵箱柱根的两个冻结端点

只执行同一固定训练根的 T501 和 T786 各一次。锁静态与原生零步的完整备份索引、初始积分、原首包、场界、目标、姿态域、场景与种子。沿用原 0.002 秒物理钟和每 100 步实际保持，每端点 34,697 步，合计 69,394 步。两冻结端点均从独审确认的同一零循环初态调用 Stage 单一控制出口。可用输入限原局部观察。原生安全到达、碰撞和超时各保留。首越界、姿态超域、接触不一致或缺测按行政终止单列并保存部分原生记录。完全相同初始历史后如实际命令分开，保留首次分歧、完整共有保持及两部末段凭证。同前缀终局配对仍按原协议判。只计安全到达与完整碰撞或超时为异终局，优先 T501 完整未到达且 T786 安全到达。 [固定根](../south_inner_eastbound_opposed_long_box_post/ROOT.json) · [原生零步](../south_inner_eastbound_opposed_long_box_post_zero_step/FINDINGS.md) · [既有端点合同](../east_apron_southbound_inside_post_release_endpoints/PROTOCOL.md)

CPU 14／15 分别绑定 T501／T786 各一不同完整物理核逻辑线程、单线程、CPU-only、独享目录。只经 Stage 资源元数据观测隔离，准入 120 秒且须含 SMT 连续 30 秒，重叠暂停本块角色并在原截止内恢复。科学总限 520 秒，角色计算及独审 370 秒，最多两次初始化、两次原生回合、69,394 物理步、零采样、更新、额外验收。单件 8 MiB、块限 18 MiB、8 GiB 零 Swap、盘余 >40 GiB、runs 9.95 GiB 加 128 MiB 预留。两角色以双方冻结端点独立复核实际命令、保持索引、原生计数、四场界、姿态、碰撞和终局，全结果逐字节比对。独审不新增物理步。备份准入 40 秒、所有原件逐件与索引远端读回 150 秒。失败和超时按合同收尾，保留部分证据与预算，不重跑已完成或已删失臂。

2026-12-08 查 Patterson 等配对设计、Agarwal 等的作者工具和少样本结论、MuJoCo 原积分可复现性及 Simchowitz 等连续反馈反例。这里只使用同一已审状态锁配对实验，不调用外部分析库。两条实际终局和近目标距离均按原档，单家族不推广成总体成功率或消融结论。 [配对设计](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf#page=31) · [作者工具](https://github.com/google-research/rliable) · [积分复现](https://mujoco.readthedocs.io/en/stable/computation/index.html#reproducibility) · [连续反馈反例](https://proceedings.mlr.press/v291/simchowitz25a.html)
