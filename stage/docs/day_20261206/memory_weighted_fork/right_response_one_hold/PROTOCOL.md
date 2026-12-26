# 右向第 19 决策的一次原生控制响应

完成并备份读回存档预检后，固定 `train_right_side_central_approach` 的原 T786 历史。复用其第 19 决策实际动作及一个原生持有的实测响应作参照。唯一新命令取先前冷审的同观测空循环状态双轴命令，执行一次至多 100 物理步。用同一原重置和工厂，在 19 个既有持有内核每个因果包、已执行命令、完整持有摘要和计费步数。第 19 包、时钟及最后一个前缀摘要完全相同才允许新命令。保存该时点积分和新持有后的积分，原状态恢复仅到第 19 决策。 [档案预检](../right_response_state_preflight/PROTOCOL.md) · [原命令诊断](../right_approach_carry_probe/FINDINGS.md)

比较有符号航向变化、参考点位移、目标距离变化和持有内实际平均位移速度，另列两个命令轴的固定差。两轴一起干预，效应归于整条已锁命令。只要执行到 100 步或原生终止即收尾，分别记录持有结束、到达、碰撞、超时、越界与删失。完成一个持有的记录用于局部响应，原整回合终局继续引用。没有替代策略上线、参数变化或训练记忆入库。无对齐或原生持有中断就归档现有记录，维持原资格。 [原闭环结果](../right_side_approach_endpoint/FINDINGS.md)

主算至多一个局部原生片段、一个重置、1,900 前缀步及最多 100 干预步，共不超过 2,000 物理步，原生接口计费上限 4，整回合上限 0。冷审只读数组和来源，逐项复算前缀证据及位置和航向差，零新物理。初等 120 秒，主算 160 秒，独审 90 秒，科学外层 490 秒，备份读回 130 秒，新增 3 MiB、单件 900 KiB。CPU14 单线程 CPU-only、整物理核含 SMT 连续隔离至少 30 秒、8 GiB 零 Swap，沿用盘限。

2026-12-07 按 MuJoCo 原文和 `mj_getState` 实现核积分字段与准确重建。短窗的双轴命令效应与闭环分布变化有关，单次对照的读数沿用当前状态范围。 [积分与可复现性](https://mujoco.readthedocs.io/en/3.3.3/computation/index.html#reproducibility) · [作者实现](https://github.com/google-deepmind/mujoco/blob/3.3.3/src/engine/engine_support.c) · [闭环分布反例](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)
