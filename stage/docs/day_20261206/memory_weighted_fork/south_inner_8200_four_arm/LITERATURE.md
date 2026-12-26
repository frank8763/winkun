# 南内带四臂续行的文献与实现核验

2026-12-11 核对 MuJoCo 3.9.0 固定版本手册复现段与作者源码的状态枚举，COLD 2025 论文的 PMLR 摘要，以及 ICLR 2026 工作的作者项目页和论文公开页面。以下只使用核到的范围。

- MuJoCo 把热启动加速度纳入 `mjSTATE_INTEGRATION`，逐位复现受版本、平台及完整积分状态约束。采用原 Stage 0.002 秒单步、100 步持有、真实控制历史重放，每个持有核原观测与包含积分的摘要。从复原得到边界积分，另核模拟器之外的循环历史与前命令。 [MuJoCo 3.9.0 复现说明](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility) · [固定版本状态枚举](https://github.com/google-deepmind/mujoco/blob/3.9.0/include/mujoco/mjtype.h)
- Simchowitz、Pfrommer 与 Jadbabaie 给出连续控制中训练分布上误差小而闭环误差可累积的构造。近期作者实现说明也研究了完全可观测设定下的噪声数据采集或动作分段，在 HalfCheetah 上报告实验。Stage 使用原前置 48 束和 120 维局部包、共享循环骨干、连续低层 drive/steer、原 0.20 米到达与碰撞及超时合同。当前只检验两个已知起态上的确定性闭环差异，引用这些工作说明固定状态首令接近的推断边界。未引入其训练方法、探索噪声或作者代码。 [COLD 2025 反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [近期作者项目页与实现入口](https://simchowitzlabpublic.github.io/action-chunking-project/)
- 归因候选包括进入末段前累积的状态与历史，以及同一状态上的末模型续行行为。已有两条随机成功和两条确定性碰撞同时改变这两项。固定重放后比较两策略，奖励、动作映射、历史、终止和原生预算相同，训练样本增量和更新次数均为零。结果按同一训练根的两个已锁起态解读，缩窄下一普通 PPO 假设。 [锁定草案](../SOUTH_INNER_8200_FOUR_ARM_PREREG_DRAFT.md) · [上轮 PPO 归因](../ppo_hold_vs_episode_attribution/FINDINGS.md)
