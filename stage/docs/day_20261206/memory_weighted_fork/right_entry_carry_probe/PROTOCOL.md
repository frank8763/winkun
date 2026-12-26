# 首次进入 1.30 米时的冻结端点与备用命令

固定右向训练根 T786 原归档的第 3 决策，距离 1.29472263 米，是原报告锁定的首次进入 1.30 米。只复算同一条历史的第 0 至第 3 包，以已存 T786 实际命令逐位匹配为准。T501 和 T786 分别保留各自从相同历史重建的循环状态，读取两个端点的实际命令。随后在第 3 包分别只清空一次额外循环状态，包内的前命令、速度、目标和观测历史保持原值。 [原进入时点](../right_side_approach_mechanism/FINDINGS.md) · [后段局部响应](../right_response_one_hold/FINDINGS.md)

报告四个双轴命令，比较保留状态下两个冻结端点的命令区间。严格低于两个原端点的驱动且转向更向右，各轴超过先前反馈核验使用的 1e−6 容差，才计为双轴超出区间。以 T786 备用命令为后续判断项。若有双轴超出，只确认在开始失去名义几何余量之前已有可辨控制备选。任何后续原生试验另行登记，本块为固定输入读数。 [历史容差](../response_feedback/PROTOCOL.md) · [原第 19 决策命令](../right_approach_carry_probe/FINDINGS.md)

主算由共享骨干复算，冷审从原两个模型独立循环前向，分别 10 个有效端点前向。锁定原生、物理、初始化、采样和更新均为零。初等 120 秒，主审各 80 秒，科学外层 470 秒，备份及逐成员读回 130 秒，新增 1 MiB、单件 128 KiB。CPU14 单线程 CPU-only、含 SMT 的核持续隔离至少 30 秒、8 GiB、零 Swap、沿用盘限。

2026-12-07 复核 de Haan 等的受控输入干预、Wen 等关于同一观测历史包含上一命令的反例，以及 PyTorch `GRU` 对空起始状态的实现。此处沿用 Stage 原模型前向和原观测包，固定只改变模型内部的循环状态。 [受控干预](https://proceedings.neurips.cc/paper/2019/file/947018640bf36a2bb609d3557a285329-Paper.pdf) · [观测历史反例](https://proceedings.neurips.cc/paper_files/paper/2020/file/1b113258af3968aaf3969ca67e744ff8-Paper.pdf) · [GRU 实现](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/rnn.py)
