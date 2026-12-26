# 3,600 步续行的文献和实现核对

2026-12-11 核对 MuJoCo 3.9.0 官方复现段、COLT 2025 正式摘要、ICLR 2026 正式摘要和作者项目页的实验及实现说明。沿用 [上一块的固定版本源码和合同](../south_inner_8200_four_arm/LITERATURE.md)，未引入外部代码。

- MuJoCo 逐位重放依赖同架构、同版本和含热启动加速度的完整积分状态。Stage 使用同一模拟器、场景和重置，重新执行原生动作，逐持有比对积分摘要及观测，并另验模拟器之外的真实历史和循环状态。 [MuJoCo 3.9.0](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility)
- 连续控制存在单步拟合误差小而闭环误差累积的构造。后续工作在完全可观测的理论设定下分析动作分段和带探索的数据，作者项目包含 HalfCheetah 等实验。Stage 保留局部 48 束、120 维历史包、0.2 秒持有、固定冻结 T786 和原生到达／碰撞／超时合同。本文借用闭环证据的判读边界，四臂之后只改变同一策略接管前的固定历史长度，两臂均使用归档选择出的同一训练根，无新训练或泛化比较。 [COLT 2025](https://proceedings.mlr.press/v291/simchowitz25a.html) · [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cd96cb9a239c37b39dbf34f3f5a4c56f-Abstract-Conference.html) · [作者项目及实现](https://simchowitzlabpublic.github.io/action-chunking-project/)
