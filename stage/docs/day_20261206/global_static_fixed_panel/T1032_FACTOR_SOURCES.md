# 研究依据与反例

2026-12-16 核对以下作者摘要或会议论文页面。未移用外部代码、模型或性能数字。

- [Social GAN](https://arxiv.org/abs/1803.10892)讨论同一观测下可能存在多种合理行人未来。本轮用可精确控制的分支给出可辨识性下界，分支等权是实验设计，不能解释为交通中的真实概率。[本地反例](T1031_TIMING_RESULTS.md)中前后段速度相加固定，估速可能泄露未来。
- [Symmetry Considerations](https://arxiv.org/abs/2403.04359)讨论机器人策略的对称性。[Partially Equivariant RL](https://arxiv.org/abs/2512.00915)指出动力学和执行限制可能破坏假定的对称性。故分开报告严格镜像和相对残差。旧固定命令已超容差，不能假定交换侧别会等价。
- [Composable Action-Conditioned Predictors](https://arxiv.org/abs/1810.07167)给出动作条件预测先例。[Sauté RL](https://proceedings.mlr.press/v162/sootla22a.html)采用状态扩充处理安全约束。本轮仅研究逐段最小值的离线监督，不采用外部规划，也不主张已有安全保证。旧晚期七个平局皆在共同前缀产生，分别预测历史和未来也可能因估计误差把实际变化压平，故设非平局和误放约束。
