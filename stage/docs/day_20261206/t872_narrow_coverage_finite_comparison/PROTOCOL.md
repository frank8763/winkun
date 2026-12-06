# T872 窄布局覆盖消融的三臂同剂量有限步

固定原保存 W′、T786 行为策略、四条共同 PPO 训练历史及原优势，严格复用 T854 的 1,165 行命令与损失门。普通中心回放、普通扰动回放、响应加权扰动回放各 32 个真实执行标签，每个训练家族占 1/2。中心均方误差用 T871 的相邻名义时段，第二行相差 0.2 秒。两个扰动臂的数据和实际命令逐字节相同，响应权重分别取 0.5 与 0.75。共同剂量为 0.00028476769164582845，使用原两命令适配器，无开发或留出样本参与损失和校正。 [固定输入](../t871_narrow_coverage_ablation_inputs/FINDINGS.md) · [有限步前置决策](../t871_narrow_coverage_ablation_inputs/FINITE_COMPARISON_NEXT.md)

从同一 W′ 重建原始各轴 Jacobian 和直接 SVD，共用相对秩阈 1e−8、T826 近零保护与原始一阶行残差上限 1e−12。每臂只有一次一阶提议。若可用，则保留该臂原切向、用 T857 方式沿固定行空间做两次残差校正与同半径重组。每臂原提议和实际写入的中间向量及终局均保留。最后一次须同时满足实际剂量误差 ≤1e−11、自身训练损失下降、共同 PPO 代理不降、原 1,165 条 float32 命令逐位不变。不替用中间向量、不改变剂量、时段或权重。三臂全过才具备另行闭环资格。 [T854 原门和训练来源](../t854_matched_finite_step/PROTOCOL.md) · [T857 有限残差规则](../t857_matched_finite_residual_correction/PROTOCOL.md)

## 2026-12-06 一手材料

Zhang §3 的修改版 Newton 回缩复用开始处的 Jacobian，文中的收敛条件与光滑等式约束相关。本研究另固定截断秩、两次校正和实际 float32 判据，保持命令单元的资格靠实算，不能借用回缩的收敛定理。TaSIL 作者实现直接对连续策略匹配导数，数值有限差分是其一项经验替代。该方法的增量稳定条件在 Stage 实测有限历史上没有得到证明，T855 已给出本系统一阶条件过但舍入跨界的反例。这里只用 Stage 已锁的原生标签和固定规则，未移入外部作者代码、规划器或教师。 [Zhang §3](https://arxiv.org/pdf/2006.14751#page=6) · [TaSIL 原文](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [作者损失代码](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L43-L79) · [Stage 舍入反例](../t855_command_rounding_audit/FINDINGS.md)

主算和冷审各 125 秒，科学外层 450 秒，备份及逐项读回 145 秒。最多三臂各三个保存位移，主审新原件合计 4 MiB，每文件 256 KiB。零原生、物理、优化器。独立冷审重建所有方向及实际位移并核哈希，CPU14 单线程 CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap、沿用原盘限额。
