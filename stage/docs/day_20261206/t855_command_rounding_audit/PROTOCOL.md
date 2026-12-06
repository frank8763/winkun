# T855 已存位移的命令舍入诊断

固定 T854 保存的 W′ 和两条实际位移。仅读原四条训练轨迹的 1,165 个观测，重建同一 Actor 的因果 carry、裁剪前 binary64 位置和实际 binary32 命令。两角色须逐项复现原变化行和峰值，用相邻 float32 可表示数的精确中点核查变化有无越过基线命令的舍入区间。分别记严格跨界、中点择偶、带符号零、相邻步变化数，以及裁剪前后差和原始一阶残差。T854 的 PPO 与逐位门及科学结论保持有效，本项不会给出新候选或技能结论。 [T854 协议](../t854_matched_finite_step/PROTOCOL.md)

NumPy nextafter 给出相邻可表示数。Goldberg 的舍入例说明上下邻点间距可以不同，中点还受择偶影响。PyTorch 执行路径通过原 Actor 的实际输出核对。定点有限步读数可定位量化差异，因果后效仍须原生闭环验证。本项不移植外部源码。 [NumPy v2.2 正式文档](https://numpy.org/doc/2.2/reference/generated/numpy.nextafter.html) · [Goldberg 原文](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) · [原闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

主算冷审各 45 秒，科学外层 265 秒，逐成员 Release 与恢复索引读回 120 秒，新原件 2 MiB。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、沿用磁盘限额。零重置、原生、物理、梯度、优化器与新提议，保留两套原始命令及哈希。
