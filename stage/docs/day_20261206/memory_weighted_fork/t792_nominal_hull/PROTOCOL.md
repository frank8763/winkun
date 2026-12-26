# 固定 T792 救回动作的无噪声凸组合检验

只读取 T792 种子 3 在第 20 决策共同历史上的 T786 碰撞原件与单命令救回原件。原输入、共同前缀原生持有摘要、两个分支循环状态、实际命令及同一已记录创新都核哈希和原独审。使用记录的 T786 名义位置参数，按原裁剪及转换先复得实际带噪命令，再构造无噪端点。实际介入使用当时 T501 的同噪声执行动作，只有两分量均处于非零内部且未触边时，才利用相邻 float32 中点反推其名义动作区间。减去同一记录创新乘以 0.05 时对双精度向外留余，并总计预留 2⁻²³ 归一化单位以包住无噪端点和最终凸融合的 float32 转换。 [原前缀及救回](../t792_single_hold_prefix/FINDINGS.md) · [原噪声合同](../../../day_20261201/t792/PROTOCOL.md) · [阶段门](../reverse_qualification/NEXT.md)

主算通过 NumPy 获取相邻数，冷审独立按 IEEE 二进制位序取相邻数。两轴共同取单标量权重的命令线段被各轴保守区间包住。检测已执行救回动作与包络的各轴间距，并报告欧氏距离下界。包络内不据此宣布可表达。只检验原历史的原命令，完整终局继续按原资格验证。T792 与部分验收共有目标，保持已有训练机制诊断口径，原验收轨迹不读取或用于参数选择。 [已有命令覆盖](../command_support/FINDINGS.md) · [研究规划](../../MEMORY_WEIGHTED_NAVIGATION_EXPERIMENT_PLAN.md)

2026-12-07 核 Goldberg 的舍入区间说明、NumPy 相邻浮点接口与 Simchowitz 等正式摘要。命令可表达和连续控制终局依赖不同证据。当前只算保守代数界，未移用其它控制接口。 [IEEE 舍入说明](https://docs.oracle.com/cd/E19059-01/stud.10/819-0499/ncg_goldberg.html) · [NumPy 相邻浮点](https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

零新增完整原生、物理、策略前向、采样和优化器。主审各 80 秒、初等 120 秒、科学外层 470 秒、备份读回 130 秒、新增 2 MiB、单件 256 KiB。CPU14 单线程 CPU-only、SMT 整核连续隔离 30 秒、8 GiB 零 Swap 与原盘限。源不合格、命令触边或预算耗尽即停止并保存原件。
