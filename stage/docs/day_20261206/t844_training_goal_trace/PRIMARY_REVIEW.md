# T844 训练目标闭环轨迹的一手资料核对（2026-12-06）

T829 的 `sector7` 训练重置下，冻结 T786 与 U 分别在 T837、T838 对同一短目标原生安全到达。T842 的固定中点上，两者均越界并在 34,697 步超时。T786 在 T831 的原全目标上也越界并超时。这五条记录共用完整积分重置、场景与时钟上限。三组同策略配对为 T786 短目标对中点及全目标，以及 U 短目标对中点。U 在全目标没有本轮可配对的确定性原件。 [短目标 T786](../t837_deterministic_donor_goal/FINDINGS.md) · [短目标 U](../t838_common_u_short_goal/FINDINGS.md) · [中点](../t842_training_goal_bridge/FINDINGS.md) · [全目标](../t831_training_donor_qualification/FINDINGS.md)

## 目标条件输入与已执行闭环

- **Andrychowicz 等，Hindsight Experience Replay，NeurIPS 2017。** §3.2–3.3、算法 1 把目标作为策略条件。在目标不改变转移动力学的设定下，回看可为已执行转移换标签并重算奖励。OpenAI Baselines 实现从同一回合取未来达到的目标，只替换采样转移里的 `g` 并重算 `r`，保留原 `u`。独立的执行入口在重置时读取 `desired_goal`，每步把当前观测和目标传给策略并执行返回的 `u`，`exploit` 模式将采样噪声幅度和随机动作概率设为零。二者提供了区分离线目标相对度量与带新目标实际执行的直接实现参照。核对了正式论文上述章节和固定提交源码，未运行上游代码。 [论文 §3.2–3.3、算法 1](https://proceedings.neurips.cc/paper_files/paper/2017/file/453fadbd8a1a3af50a9df4df899537b5-Paper.pdf#page=4) · [作者重标记](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/her/her_sampler.py#L26-L54) · [作者闭环与去噪入口](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/her/rollout.py#L44-L92) · [Actor 的目标拼接](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/her/actor_critic.py#L24-L36)
- **Ghosh 等，GCSL，ICLR 2021。** §3.1 和附录 A.1 将已访问的未来状态及其时域作为旧动作的监督条件。作者 `buffer.py` 从旧轨迹抽取这三个量，`evaluate_policy` 则另外以 `noise=0, greedy=True` 的默认评估配置采集，并用末状态距离阈值判定成功。T844 采用这种区分，安全到达及越界继续沿用 Stage 原生记录。机械臂等基准的时域和末距阈值不移植到车体控制。核对 arXiv v4 正文与附录，以及作者固定提交中两个入口。 [论文 §3.1](https://arxiv.org/html/1912.06088v4#S3.SS1) · [作者标签](https://github.com/dibyaghosh/gcsl/blob/cfae5609cee79e5a2228fb7653451023c41a64cb/gcsl/algo/buffer.py#L109-L121) · [作者闭环评估](https://github.com/dibyaghosh/gcsl/blob/cfae5609cee79e5a2228fb7653451023c41a64cb/gcsl/algo/gcsl.py#L321-L338)

## 未执行动作的归因边界

- **Fujimoto、Meger 与 Precup，ICML 2019。** §4.1 的引理 1 和定理 2 在表格型 MDP 中给出了确定性情形的覆盖边界。已记录的一个确定性转移足以确定该状态、动作对的后继，但整条替代策略的精确评估依赖其经过的状态、动作对都有相应覆盖。借此可说明 T844 的档案限制。若档案在某完整状态只有原命令或两条双轴皆变的命令，两个确定性转移规则可以对全部已执行命令一致，却对“只换一轴”的未执行命令给出不同后继。实际车辆的单轴效果需要额外干预证据或经过验证的结构假设。 [论文 §4.1，引理 1 与定理 2](https://proceedings.mlr.press/v97/fujimoto19a/fujimoto19a.pdf#page=5)
- **Oberst 与 Sontag，ICML 2019。** §3.1 与补充材料图 1 给出离散随机转移的另一反例。两种结构模型共享各动作下的边缘转移分布，但从同一已见结果推断替代动作时，一个给出状态 3，另一个给出状态 4。其随机假设与本轮确定性档案不同。该反例说明轨迹级反事实取决于额外的转移结构，T844 的直接限制仍是未执行的同状态单轴命令及其后续反馈缺少证据。 [论文 §3.1](https://proceedings.mlr.press/v97/oberst19a/oberst19a.pdf#page=4) · [补充材料图 1](https://proceedings.mlr.press/v97/oberst19a/oberst19a-supp.pdf#page=3)

## T844 的判读

先核实每组同策略配对的完整重置和首观测，确认只有目标字段不同后，才把首个实际执行命令差报告为该固定初态下对目标输入的响应。随后按共有原生步对齐，记录最早采样位姿分歧。其后两条闭环的状态、观测和命令会共同变化，各时点的命令差只描述已经发生的两条路径。 [T844 协议](PROTOCOL.md)

逐条按自身原目标报告最近决策边界、目标相对位移、越界前最近距离、首个记录到越界的原生步区间、该段实际命令及段首段末位姿，并保留终局。最近距离的精度限于决策采样，首次越界时间的精度限于原记录区间。命令与越界的时序可区分先越界、后接近目标和其他已观测顺序，单轴归因仍缺干预对照。五条轨迹属于同一训练重置的配对记录，只支持本重置上的观测结论。T844 仅分析训练档案，零模型、零优化器、零物理，东北及其他验收均排除在此次读取和选点之外。 [T844 协议](PROTOCOL.md)
