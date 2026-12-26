# 固定右向首段的循环状态干预

静止首包的目标与激光因子诊断限定于第零决策。现已定位原生右向双失败在第 19 决策首次越过名义恒曲率界。下一固定读取这两条训练侧档案最先 20 个连续因果首包，并分别归零初始 carry 重建实际同分支命令。当第 19 包、目标、所有传感值与包内前命令固定时，只比较历史 carry 与空 carry 下两端实执行控制。交叉前向两端均读每条历史，实际执行臂的前 20 命令逐位相同才准解释差值。 [原闭环](../right_side_approach_endpoint/FINDINGS.md) · [时点独审](../right_side_approach_mechanism/FINDINGS.md) · [端点等价](../endpoint_qualification/FINDINGS.md)

每个历史、每个原分支报告第 0 实执行输出、第 19 有效历史输出、同包空 carry 输出，以及两者的实际两轴差。保持包内堆叠历史、物理状态和前命令，干预仅是模型的额外循环状态。所有正反输入不执行物理，不推断空 carry 下会走出的路线，也不重启任何已完成原生。主算由原共享骨干，冷审以原两模型各自循环前向。各 84 个有效端点前向，无原生、物理、初始化、采样、优化器。主审各 80 秒、初等 120 秒、科学外层 470 秒、读回 130 秒、总新原件 1 MiB、每件 128 KiB。CPU14 单线程 CPU-only、物理核连续隔离 30 秒、8 GiB 零 Swap、旧盘限。

2026-12-07 核 de Haan 等受控输入干预及 Wen 等关于上一动作相关性与状态分布的反例。保留实际包内历史只隔离额外循环状态，读数限于已存首段。 [干预诊断](https://proceedings.neurips.cc/paper/2019/file/947018640bf36a2bb609d3557a285329-Paper.pdf) · [行为克隆依赖历史](https://papers.neurips.cc/paper_files/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html)
