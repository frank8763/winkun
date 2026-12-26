# 南内带 7,800 步验证的文献与实现核对

2026-12-11 复核 MuJoCo 3.9.0 官方手册的复现段、官方模拟手册关于原生动作序列重放的说明、COLT 2025 正式摘要，以及近期作者项目页的完全可观测假设和实验说明。沿用 [3,600 步资料](../south_inner_3600_two_arm/LITERATURE.md) 的固定版本证据，未引入外部代码。

- MuJoCo 的逐位复现依赖同版本和架构，并要求保留求解器热启动等完整积分状态。本块从同一原生重置真实执行锁定的动作，核逐持有积分摘要、观测、计步和执行历史。策略循环状态由相同的局部输入重建，并独立核对。 [固定版本复现说明](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility) · [作者模拟手册](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/simulation.rst)
- 连续控制里固定历史上的动作误差和实际闭环表现可以分离。近期动作分段及探索采集研究以完全可观测确定性系统说明边界，并报告 HalfCheetah 等任务。Stage 的受试变量只是成功归档在 7,800 步的末段状态及实际局部历史，沿用冻结循环策略、原 48 束、单一低层连续执行口、0.2 秒持有及原生终止。记录实际闭环终局，无训练数据或更新增量。 [COLT 2025 反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [作者项目及实现](https://simchowitzlabpublic.github.io/action-chunking-project/)
