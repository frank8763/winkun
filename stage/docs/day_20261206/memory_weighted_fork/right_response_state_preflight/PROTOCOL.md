# 右向第 19 决策的存档状态预检

只用训练专用 `train_right_side_central_approach` 固定 T786 原生闭环及已通过独审的第 19 决策循环状态诊断。核原重置及零步积分、首包、原目标、前 19 个实际命令、逐持有摘要、完整因果观测连续性、原生时钟与第 19 决策两侧位姿。核实积分档案保存时点，写下各字段 SHA256。该决策的实际双轴命令须与先前保留循环状态的命令逐位相同，备用命令只采用先前已审的同包空循环状态读数。 [原生终局](../right_side_approach_endpoint/FINDINGS.md) · [两条已测命令](../right_approach_carry_probe/FINDINGS.md)

报告第 19 决策原持有的实际位移、转角和目标距离变化。若只保存起点／终点的完整积分，登记未来仅恢复第 19 决策前的 1,900 个物理步，即每个持有均须逐位复现实际命令、当时观测和完整持有摘要。运行入口还需核第 19 决策当前观测及原生时钟。Stage 的持有摘要包含下一包、下一历史与持有末的完整积分。原生短窗诊断须独立登记，复用现有原控制响应为对照，不补跑已完成的原整回合。 [既有持有复核](../north_suffix/PROTOCOL.md)

主算从原冷审支持的档案和主算循环报告读取，独审从原循环冷审报告核同一命令，另以标量位姿计算复核回执。新增 0 原生、0 物理、0 初始化、0 前向、0 更新。初等 120 秒，主审各 80 秒，科学外层 470 秒，备份读回 130 秒，新增 1 MiB，单件 128 KiB。CPU14 单线程 CPU-only、整物理核连续隔离 30 秒、8 GiB、零 Swap，沿用现行磁盘限额。

2026-12-07 复核 MuJoCo 3.3.3 对完整积分状态及求解器热启动的说明与作者 `mj_getState` 实现。局部响应以完整积分和真实历史复现为前提。Pfrommer 等的初态干预结论依赖实验假设，此处不由单个短窗外推整回合终局。 [MuJoCo 可复现性](https://mujoco.readthedocs.io/en/3.3.3/computation/index.html#reproducibility) · [作者状态实现](https://github.com/google-deepmind/mujoco/blob/3.3.3/src/engine/engine_support.c) · [干预限制](https://arxiv.org/html/2307.15980v3#S3)
