# T856 固定半径残差校正的十项合成资格

沿用 T855 的方案、原相对秩阈 1e−8 和原剂量。只核对十项固定合成输入。包括已知半径、带曲率的训练侧舍入反例、秩亏残差及零秩残差，并核查恰满、临界和超半径的拒绝，以及非有限、切向未分辨和子空间不正交。带曲率例只做两次固定 Jacobian 校正，要求实测值回到原 float32 命令。所有合成读数均与模型及评估数据无关。 [前置诊断和拟议算法](../t855_command_rounding_audit/NEXT_FINITE_STEP.md)

Absil 与 Malick §7 将满行秩作为局部约束求解的条件之一。Zhang 2020 预印本 §2–3 讨论 Newton 回缩及固定初始 Jacobian 的修改版，其结果依赖相应的光滑与收敛条件。Stage 采用固定两次残差更新、在保留行空间计算校正，再恢复指定 L2 半径，并单列 Jacobian 未能解释的残差。这次只验证可实现的数值合同，不借用流形收敛结论。 [Absil 与 Malick 作者版](https://sites.uclouvain.be/absil/2010-038_retractions/80252.pdf) · [Zhang 预印本及算法 2.1](https://arxiv.org/pdf/2006.14751) · [既有实测量化反例](../t855_command_rounding_audit/FINDINGS.md)

主算冷审各 35 秒，科学外层 250 秒，Release 和索引逐字节读回 120 秒，新原件 1 MiB。CPU14 单线程 CPU-only，含 SMT 连续 30 秒隔离，8 GiB 零 Swap，沿用现行磁盘限额。零模型、实际轨迹、梯度、优化器、重置、物理、原生与新候选。通过后才可登记真实固定半径校正。
