# T846 前瞻普通 PPO 压力对照的一手依据

2026-12-06。拟议的 T846 测量一次固定的新数据 PPO 更新块后，冻结 T786 的四项既有开发成功各自是否保留。四例包括两项旧能力和两项历史习得能力。T845 所核的后两项从同一 T501 的碰撞或超时变为 T786 的安全到达，其评估根与 T786 的训练根分开。两项成功来自同一个训练过程和同一末轮权重。T846 复用这四例的历史更新前读数，更新后的四次固定冻结运行才是本轮新增的配对证据。 [T845 基线来源](../t845_t786_baseline_provenance/PRIMARY_REVIEW.md) · [T845 归档协议](../t845_t786_baseline_provenance/PROTOCOL.md)

## PPO 更新与证据边界

Schulman 等的 PPO-Clip 从当前行为策略采样，固定样本的旧策略似然与优势估计，再在同一批样本上做多步代理目标优化。OpenAI Baselines PPO2 的固定提交保留采样时的动作负对数似然，在一批新交互后运行多轮小批优化。实现还包含价值损失、熵项和各自的系数。T846 的“普通 PPO”特指 Stage 的裁剪策略目标在固定价值基线上做一次采样更新块。由同一冻结 T786 在 T837 短目标和 T842 中点这两个训练专用目标采集共四个新回合，执行固定四次 Actor Adam，已有 Value 及其 Adam 状态全程冻结。旧任务回放、保持干预和留出训练均为零。这四次 Adam 共用一批行为数据，因此提供一个更新块、一个实现条件和一条学习谱系。 [PPO 原论文 §3、式 7](https://arxiv.org/pdf/1707.06347v2#page=3) · [§5、算法 1](https://arxiv.org/pdf/1707.06347v2#page=5) · [PPO2 采样器](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/runner.py#L25-L70) · [PPO2 优化循环](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/ppo2.py#L137-L180) · [PPO2 损失与 Adam](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py#L50-L102)

裁剪作用于代理目标的样本项。Wang 等的定理 2 给出反例条件。在一个样本的似然比已越过裁剪边界时，该样本对目标的梯度可为零，整体目标的一步梯度更新仍可把同一似然比继续推离 1。定理 3 在其分布族假设下进一步构造了单个采样动作的似然比落在裁剪区间、该状态的分布 KL 却可任意大的情形。实证中，作者将裁剪上界设为 1.2，普通 PPO 在各连续控制任务观测到的最大采样似然比均超过 3。这些结论涉及代理和分布，Stage 的旧能力保持仍以各条自主闭环的终局为准。 [Wang 等，UAI 论文定理 2、3](https://proceedings.mlr.press/v115/wang20b/wang20b.pdf#page=4) · [§6、图 3–5](https://proceedings.mlr.press/v115/wang20b/wang20b.pdf#page=7)

## 四条配对终局能回答的问题

- Continual World §4.1 将遗忘定义为同一任务在其训练结束时到序列结束时的性能下降，并另外报告平均成功率和前向迁移。T846 借鉴逐例前后比较。对每个固定开发案例，沿用匹配的重置、目标、时限和安全判据。更新前安全到达、更新后完整运行失败对应一次该例失守。分别报告两旧例与两历史习得例的安全到达、碰撞、越界和超时，缺测保留为缺测。T837 有冻结 T786 的短目标安全到达，T842 的固定中点在冻结 T786 下越界并超时，两者在本轮均属训练侧。回合回报和样本分布读数可用于解释更新，四条开发终局用于判断保持。 [Continual World §4.1、式 1–3](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4) · [T837 训练短目标](../t837_deterministic_donor_goal/FINDINGS.md) · [T842 训练中点](../t842_training_goal_bridge/FINDINGS.md)
- 若两旧例均保持，本轮可报告这一个普通更新块在这两例上的零观察失守。若有旧例失守，可报告具体哪一例以及两项历史习得能力是否保留。受保护策略的优势需要同一父策略、Actor Adam 起态、固定 Value、采样数据和优化预算下的干预臂终局，且比较同一组案例。T846 提供这一问题的单次普通臂记录。既有 T817 给出一个本地反例。普通臂真实完成两批共八次 Actor 更新，仍保持旧 2/2、近期 2/2，联合保护臂也保持四例。该次更新用的是归档经验，结论限于那次对照。 [T817 逐例自主闭环结果](../../day_20261205/t817_direction_control/continual_autonomous_panel/RESULTS.md)
- CoinRun §3.2 在同一生成分布内划出未见测试关卡，参数冻结后做零样本测试，另做五次独立训练重复。T846 的四例已有历史开发验收记录，其中两根的独立性只涉及 T786 的训练来源。固定案例的前后变化可用作开发保持证据。论文若主张未见任务泛化，证据来自开发选择完成后对独立留出任务的冻结评估。学习随机性的结论则需要独立训练重复。 [CoinRun §3.2、图 2](https://proceedings.mlr.press/v97/cobbe19a/cobbe19a.pdf#page=3) · [T845 开发案例归属](../t845_t786_baseline_provenance/PRIMARY_REVIEW.md)
