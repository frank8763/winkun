# T878 同时点中心回放的有限步资格

T871 的中心标签用了同块的 t 和 t+100 步，扰动标签的两个分支均来自 t。本项把每块名义中心只取 t 的真实执行命令，保留原两槽合计权重。两训练家族各八行，每行占该家族的 1/8，每家族仍占总损失 1/2。各块时间来自 T871 冻结清单，核对两扰动分支清单的时间和名义历史的完整前缀。运行只读取既有两条训练名义轨迹与原共用 PPO 批。既有开发或留出终局不参与取行、损失或参数计算。普通扰动和响应加权继续使用已独审的固定 T872 结果。 [原设计差异](../t875_narrow_coverage_figures/EXACT_TIME_CONTROL_NEXT.md) · [共同有限步合同](../t872_narrow_coverage_finite_comparison/PROTOCOL.md)

同一保存 W′、参数掩码、PPO 批及实执行命令参考。仅提议一个方向，共用 T872 的直接 SVD、原相对秩阈值、T826 近零保护、原行残差上限 1e−12、剂量 0.00028476769164582845。最多两次固定半径校正。第二次结果须满足实际剂量偏差不超过 1e−11、自身实际回放损失下降、共同 PPO 代理不降和 1,165 行实际命令逐位相同。仅通过后核已存完全同策略评估，若无，再单独登记同一四项闭环。时间对齐后的中心每块只有一种观察，扰动每块有两种观察。标签时间相同、总权重相同，保留不同的状态覆盖与独立行数。 [冻结保存策略](../t849_t792_saved_recovery_provenance/FINDINGS.md) · [T871 输入](../t871_narrow_coverage_ablation_inputs/PROTOCOL.md)

## 一手方法依据

DART 的第 4 节区分名义指令和扰动实际执行，这里把中心与扰动比较的命令时点严格对齐。TaSIL 的第 3 节说明了局部响应匹配依赖的稳定性条件。有限历史中的资格结果只用于触发固定原生评估。Zhang 第 3 节的修改 Newton 回缩说明固定 Jacobian 校正的来历，实际判据仍逐位检查 Stage float32 命令。 [DART](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf) · [TaSIL](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [Zhang](https://arxiv.org/pdf/2006.14751#page=6)

主算和冷审各 125 秒，每次最多一提议两校正，独审从原训练行和 W′ 重建数值与哈希。初始等候隔离上限 140 秒，科学外层 510 秒，备份与索引读回 145 秒。新原件上限 3 MiB，单文件 256 KiB。零原生、物理、优化器和外部规划，CPU14 单线程 CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap，现有磁盘限额。
