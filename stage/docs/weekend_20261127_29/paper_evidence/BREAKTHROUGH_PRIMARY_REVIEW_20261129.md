# T765 后的突破：先区分“拟合不到、平均错、走偏、未保持”

日期：2026-11-29（Asia/Shanghai）。本次仅一手文献、作者源码及现有 Stage 文档/JSON 阅读；新增模型推理、优化器、原生模拟均为 0，无新训练许可或协议。未读取其他聊天或 Phase 研究。以下是待检验解释，不是已确诊原因。

## 本项目已知与不能推断的内容

[T765 结果](T765_SUCCESS_CONSOLIDATION_RESULTS.md)：5 条 T764 成功轨迹、1934 决策，fresh 零残差头、冻结 recurrent body、5986 可训练参数，256 次 raw sampled-action MSE 更新。平衡损失 .021664→.00972822；开发 T763 1/8 safe、6 collision→T765 2/8 safe、3 collision。sector2 两例新增，sector0 原成功丢失，源起点仅 1/2，两个门均失败。这说明成功经验能转成部分确定性能力，不能说明所有成功经验都可被当前头复现。

训练集只有 T764 的成功轨迹，未纳入 T763 原确定性成功轨迹；而 T765 从 fresh 零头开始。因此原成功丢失至少也符合“没有 rehearsal 约束”，不能直接命名为已证实的梯度冲突或顺序遗忘。sector0 虽有三条随机成功，源起点仍闭环复现失败，另有需要解释的能力缺口；这本身不能确定该组的动作拟合误差。

[既有 SOURCE_QUALIFICATION](../t765/SOURCE_QUALIFICATION.json) 已报告每条 residual bound 超界比例 1.94–6.16%、逐条 relaxed squared-error floor。按同一 equal-sector/equal-episode 聚合约 .0002261，低于最终 .00972822。这不是新发现，也不能证明 .3 bound 无害：少数关键时刻可能决定成败；逐状态独立可选动作只是放松下界，不保证共享神经网络可实现整条轨迹。

## 一手依据与反证边界

| 来源与实际查看范围 | 可借用的机制 | 不可直接迁移的结论 |
|---|---|---|
| Chi 等，[Diffusion Policy，arXiv v5/2024-03-14](https://arxiv.org/html/2303.04137v5)，重点阅读 §4.1–4.3、§8–10；[作者 lowdim policy 源码](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/policy/diffusion_unet_lowdim_policy.py)，`predict_action`/`compute_loss` | 同一条件可有多种有效动作；还需要单次 rollout 内的时序承诺。作者源码的 MSE 是条件去噪/轨迹预测目标，并非把所有 raw 动作回归为一个确定值。 | 多模态表示不是充分解：论文 §9 承认示范不足和推理延迟限制，Fig.3 的其他多模态模型仍有坍缩/不承诺。操纵任务、位置控制、动作序列与 Stage 不匹配；不能据此直接换 diffusion。 |
| Ross 等，[DAgger，AISTATS 2011 正文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)，§2–4 的分布、代价界、Algorithm3.1及有限样本条件 | demo 分布误差与自身闭环分布误差不同；长时程可能放大小偏差。 | 二次界是特定假设下的最坏情况，不能把 T765 的 MSE 数值代入。DAgger 要在 learner 访问状态上取得 expert 标签；现有 5 条轨迹不提供这种 oracle，也不证明 RL 必须先有示范。本文仅借诊断视角，不引入运行时教师。 |
| Johannink 等，[Residual RL，arXiv:1812.03201](https://arxiv.org/pdf/1812.03201)，§III 式(5)/算法与 §V–VI 控制噪声、偏置和结果 | residual 与固定基策略叠加，能力取决于叠加后的动作与动态耦合。 | 作者实验支持部分偏置恢复；不提供任意残差上界下的普遍可达性定理。Stage 的 .3 上界必须按自身动作代码核算，不能借论文宣布足够。该论文未核验作者完整实现。 |
| Lopez-Paz/Ranzato，[GEM，arXiv v6/2022-09-13](https://arxiv.org/pdf/1706.08840)，§2–3及约束(6)–(8)；[作者 gem.py](https://github.com/facebookresearch/GradientEpisodicMemory/blob/master/model/gem.py)，memory、projection、SGD、observe 全部相关路径 | 分组历史记忆及损失约束可暴露 competing skills；梯度负内积只是一种局部诊断。 | 正文明确依赖局部线性与代表性记忆；作者采用 SGD，且任务描述/部分输出掩码与单 Actor 场景不匹配。不能把 raw 梯度投影当实际 Adam 位移保持，更不能把示范损失保持当原生成功保持；不采用 runtime taskID。 |

以上为定向全文相关章节阅读与源码片段核对，非逐字读完所有附录、未复现论文，也非穷尽检索。源码链接是 2026-11-29 访问的浮动 main/master，未下载或采用代码；若后续采用须另锁 commit/许可证。

## 新训练前应得到的判别结果

1. **先拆动作误差的时间结构。** 在既有记录上，按每条 episode、原生时间段、动作坐标报告误差分位数和最大误差；将既有 bound 超界位置与第一次显著轨迹偏离之前的时段对应。只复用旧 floor，不再重复整体 support 审计。若大误差/超界集中在早期关键转向，先处理表达/标签问题；若原轨迹动作已很准而闭环仍提前离开，优先考虑分布偏移。不能以全程平均损失判断关键动作够准。

2. **检查条件冲突，而非按 sector 宣布多模态。** 在实际 Actor 可见的因果输入（含正确 recurrent carry）上寻找跨 episode 的近邻，分开报告输入距离、raw 动作距离、前后动作序列及探索 innovation。只在足够相似条件仍要求不同的连贯动作时，才有“确定性平均错误”的证据。不同 sector 本来可区分；近邻不是同一状态，5 条轨迹也不足以可靠估计条件密度。若冲突只来自未观测的探索状态，需区别可学习的行为模式与随机扰动，不得以未来成功标签充当运行时输入。

3. **将拟合误差与闭环偏移分账。** 用已存轨迹比较候选在 demonstration histories 上的误差与自身真实失败 histories 对示范的覆盖；时间对齐之外同时看物理状态/目标相对状态和 carry，禁止将不同路径同一秒硬配对成因果解释。第一偏离时间应早于失败端点。如果缺少必要候选输出或 carry，明确标成尚缺诊断，另锁零更新预算，不能在本阅读任务中偷偷运行模型。

4. **保持检验必须包含原成功行为。** 将 T763 原 safe 轨迹明确列为独立历史行为参考，区别于 T764 五条样本。先确认其记录及因果重建资格。以后若批准学习，记录每组损失变化和实际 Adam 参数位移对各组损失的方向导数；同时保留最终原生固定门槛。若该旧行为未进目标，丢失首先是无保持承诺；只有观察到合格保留目标被更新损害，才能升级到具体干扰结论。单次负内积不证明两种能力无法共存。

决策顺序：关键时刻 residual 支持/动作拟合 → 因果条件冲突 → 自身闭环偏移 → 原成功行为保持。最终损失仍不为零并不意味着优化已饱和，固定 256 步结束也不是平台证据；不能从这一点反向批准追加更新。只在对应证据成立时选择下一单因素；没有证据就不增加训练轮数、网络、seed 或 classifier。sector4/6 没有成功示范是本批覆盖事实，不是 on-policy RL 无法学习的证明。全正样本风险 critic 不因此恢复资格。
