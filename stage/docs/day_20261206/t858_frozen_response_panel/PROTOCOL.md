# T858 保存 W′ 的匹配闭环恢复与保持

仅用 T857 两次校正后通过同剂量、训练损失、PPO 和实际命令门的两个固定哈希，保存后重载实际适配器。T849 归档 W′ 同一旧项的碰撞已逐字节复现，且另一旧项与两个独立于训练根的新项都已安全到达。复用这些前后状态证据，旧控制不重复。四项验收不参与参数或选择。任务固定依次为 dev_task6_21、hold_task6_06、sector2、sector5，每项均普通在前、响应加权在后。全部用原积分、原首观测、原场景、原时钟及确定性 Actor，从零 carry 原生闭环。 [历史基线](../t849_t792_saved_recovery_provenance/FINDINGS.md) · [T857 冷审](../t857_matched_finite_residual_correction/FINDINGS.md)

主门要求响应加权至少多救回一个普通臂未救回的真实旧失例，且保持 W′ 和普通已安全的旧项、保住两个新项并且无新增碰撞。两臂等价终局时，按实际分别记录恢复与新保持。缺测不记失败。1,165 训练命令逐位一致的条件不推断验收轨迹会一致。连续动作模仿的理论反例给出窄分布下训练与闭环误差可能分离，TaSIL 的闭环界则依赖专家增量稳定性。Stage 以既有独立评估根上的实际接触和终局判定。 [原配对计划](../retention_next/PLAN.md) · [COLT 2025 反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [TaSIL 原文](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf)

至多 8 原生、232,124 物理步、14 计费调用，包括每项零步重置检查、每个实际尝试、工作器进退。主算 350 秒，其中最末 30 秒保留结束与核账，冷审 105 秒且不新增原生。科学外层 680 秒，逐成员 Release 与索引读回 150 秒，新原件 10 MiB。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、沿用磁盘限额。部分记录单列已计物理步。所有正负终局、缺测与原件保留，零梯度、优化器或其他策略更新。
