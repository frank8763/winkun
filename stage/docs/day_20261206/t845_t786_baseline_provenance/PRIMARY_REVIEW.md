# T845 固定开发验收的文献依据

2026-12-06。本文结合公开论文、固定提交的源码和 T786 归档文字与合同，核对四个读数各自支持的结论。

## 先确定策略掌握了什么，再测同一任务是否遗忘

- Wołczyk 等在 NeurIPS 2021 的 Continual World 预先规定 CW10 的任务顺序，CW20 将它完整重复两次。§4.1 用独立训练的单任务曲线计算前向迁移，衡量已有经验是否加快新任务学习。遗忘量则取同一持续学习策略在该任务训练段结束时与全序列结束时的成功率之差。独立单任务参照和旧任务的配对时间点各回答一个问题。arXiv 初版于 2021-05-23 提交，v3 于 2021-10-28 提交。 [论文 §4.1](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4) · [arXiv 版本记录](https://arxiv.org/abs/2105.10919v3)
- Continual World 作者实现固定于 2023-05-18 的提交 `73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa`。`run_single.py` 单独创建同一任务的训练环境与测试环境，`run_cl.py` 为序列中的每项构造测试环境。统计实现对每个旧任务比较其训练段末最后五条评估记录的均值与全序列末最后五条的均值，前向迁移另取按任务匹配的单任务曲线。Stage 用逐例确定性终局，借鉴的是按任务保存前后读数。 [固定序列](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/continualworld/tasks.py#L1-L16) · [单任务入口](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/run_single.py#L37-L53) · [序列入口](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/run_cl.py#L46-L57) · [遗忘统计](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/continualworld/results_processing/tables.py#L96-L142) · [前向迁移统计](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/continualworld/results_processing/tables.py#L145-L193)
- 同一论文的 CW10 补充表 14 给出两个都报告为 **0.87** 的序列末平均成功率。多头 PackNet 的遗忘量点估计为 **+0.01**，单头加任务 one-hot 的 PackNet 为 **−0.01**。两个区间有重叠。这个例子说明从相同的汇总读数无法倒推出逐任务发生了何种变化，也无法确定一次特定更新是否造成失守。 [论文补充材料表 14](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Supplemental.pdf#page=18)

## 已用过的开发案例只能支持其原有比较

Lin 等在 NeurIPS 2021 的 CLEAR §4.2 定义先测后用的流式评估。用时段 `i` 训练得到的模型先预测时段 `i+1`，评估后可把该批数据用于下一次训练。论文明确指出，所有批次都进入训练后，评估历史任务的保持能力便缺少独立留出数据。2022-01-17 为 arXiv 首次提交日期。论文作者实现于 2022-04-08 合入 Avalanche，固定提交 `fadfd4281c0ab0f3844d3ecdc8155ebc47299371` 在流式模式为训练和测试读取同一批次的完整数据，在 IID 模式读取独立的训练与测试分割。流式读数的资格来自先测后用的时间顺序。 [论文 §4.2](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/2838023a778dfaecdc212708f721b788-Paper-round2.pdf#page=7) · [arXiv 版本记录](https://arxiv.org/abs/2201.06289v3) · [作者合并记录](https://github.com/ContinualAI/avalanche/pull/972) · [固定数据分割实现](https://github.com/ContinualAI/avalanche/blob/fadfd4281c0ab0f3844d3ecdc8155ebc47299371/avalanche/benchmarks/classic/clear.py#L63-L86) · [分割选择](https://github.com/ContinualAI/avalanche/blob/fadfd4281c0ab0f3844d3ecdc8155ebc47299371/avalanche/benchmarks/classic/clear.py#L124-L134)

## 对 T845 的归档判定

T786 的 16 个有种子训练请求只使用 `t502_field_sector0_offset1` 和 `t502_field_sector7_offset2`，每个八次。T845 复核的四例来自训练后的固定验收。两旧例 `dev_task6_21` 和 `hold_task6_06` 在 T501 与冻结 T786 均安全到达，可给后续同谱系比较提供更新前已掌握的读数。两新例 `t502_field_sector2_offset1` 和 `t502_field_sector5_offset1` 的训练请求排重结果与合同一致，分别从 T501 的碰撞、超时变为冻结 T786 的安全到达。两例共用一次训练和同一末轮权重，独立性来自验收根与训练根分开。四例均已用于开发验收，论文若要声称对未见任务泛化，仍需独立留出证据。这里的历史基线与习得见证归属 T786 谱系，T817 U 仍取本身的证据。 [T786 输入合同](../../day_20261130/t786/INPUT_CONTRACT.json) · [T786 归档结果](../../day_20261130/t786/RESULTS.md) · [T844 下一项核对](../t844_training_goal_trace/NEXT.md)

若将来另行锁定压力对照，能计为遗忘的读数是同一旧根在相同重置、目标与终局规则下，从更新前安全到达变为普通更新后完整闭环失败。同期还须逐个核对两新根是否保持安全到达。缺测保留为缺测。历史四例在 T845 中提供的是比较起点，下一次普通更新的成对终局目前待测。 [T844 下一项核对](../t844_training_goal_trace/NEXT.md)
