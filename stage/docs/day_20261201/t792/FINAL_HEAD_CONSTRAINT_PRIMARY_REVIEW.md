# 最终可训练子集内的 PPO 动作约束：一手文献核对

检索日期：2026-12-02。仅 Stage 文档、源码与公开一手论文/作者实现；本任务未加载模型、前向、反向、调用优化器或原生模拟器，未注册或启动实验。

**建议先修正约束对象：从一开始就在最终允许改变的参数子集内求解，并在 Adam 之后、最终 Actor 重建和执行动作转换之后验收。** 这能修复当前 D 的构造合同，但不能直接证明抗遗忘有效，更不能证明安全。输出 Jacobian 保护、实际 Adam 步投影、continual PPO 中的 Adam 后投影均有明确先例；当前应写成受既有方法启发的待验证机制。

## 项目中已确认的具体问题

`fixed_batch_gate.make_d` 先同时开放 drive/steer，按联合动作方向求修正，成功后才恢复 drive。最后只检查 drive 不变、steer 有改变；原有目标条件没有作为最终候选的必过条件。`multibatch_retention.corrections` 已额外保存 `D_after_drive_restore`，暴露了两者不一致。见[构造源码](../../../experiments/t792_paired_noise/fixed_batch_gate.py)、[读回源码](../../../experiments/t792_paired_noise/multibatch_retention.py)与[本批结果](fresh_retention_batch/RESULTS.md)。

这里的 `endpoint_reached` **不是双维动作精确等于目标**。`outcome_margin.commands` 实际判断 `nᵀ(a − a_target) ≥ 0`，其中 `n` 是失败命令到参考命令的单位方向；它是联合动作的有向半空间代理。[预检原件](fresh_retention_batch/PREFLIGHT.json)中，联合求解时该条件为 true、到目标距离仍为约 `6.04e−5`；恢复 drive 后为 false、距离约 `9.65e−5`。这些是预检读数；[正式批次报告](fresh_retention_batch/RESULTS.md)也明确最终恢复 drive 后未达到原代理端点。不能把联合临时模型的达标转写成最终部署模型达标。[代理源码](../../../experiments/t792_paired_noise/outcome_margin.py)

本批 W/U/D 均旧任务 2/2、新任务 2/2；S 旧任务 2/2、新任务 1/2。W 无旧失例，D 相对各组少丢旧任务均为 0，抗遗忘优势门未通过。D 比 S 多保住一个已学新任务，是单批已曝光面板的观察。[正式结果](fresh_retention_batch/RESULTS.md)

## 已有方法覆盖到哪里

| 一手来源与查看范围 | 已有内容 | 对本候选的限制 |
|---|---|---|
| [GEM，NeurIPS 2017，§3、式6–8](https://proceedings.neurips.cc/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf)；[A-GEM，ICLR 2019，§4、附录C/D.2](https://arxiv.org/pdf/1812.00420) | GEM 对每个旧任务的记忆损失建立一阶不增约束；A-GEM 将其合并为记忆批次平均梯度的一条半空间约束，冲突时作最小欧氏修正。 | “用旧经验约束新任务更新”不是新机制。平均约束可掩盖个别任务退化；梯度内积条件依赖局部近似，不能当成每条旧任务闭环成功证明。 |
| [OGD，AISTATS 2020，§3、式7–8、算法1](https://proceedings.mlr.press/v108/farajtabar20a/farajtabar20a.pdf) | 保护旧样本输出坐标的参数梯度空间，将更新投到其正交补；论文用旧任务参数处 Jacobian 近似当前 Jacobian。 | “直接保护动作输出而非损失”仍有明确谱系。输出 Jacobian 比拟合已很好的 MSE 损失梯度提供更直接的局部敏感方向，但有限步、稀疏锚点与闭环覆盖仍须验证。 |
| [Adam-NSCL，CVPR 2021，§4、算法1](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Training_Networks_in_Null_Space_of_Feature_Covariance_for_Continual_CVPR_2021_paper.pdf) | 先由 Adam 生成候选参数更新，再逐层投到旧输入特征协方差的近似零空间。 | “约束真实 Adam 位移”已有先例；其层特征近似零空间与当前部署动作约束不是同一对象。 |
| [SGP/Adam-GP，AAAI 2023，§5、附录E/算法2/图9](https://arxiv.org/pdf/2302.01386)；[固定版本 Adam 实现](https://github.com/sahagobinda/SGP/blob/a80e5eac14e5ec90a3ebccc6cf5c4554feb45087/RL_Experiments/rl_module/adam_custom.py#L28-L47)与[PPO 调用](https://github.com/sahagobinda/SGP/blob/a80e5eac14e5ec90a3ebccc6cf5c4554feb45087/RL_Experiments/rl_module/ppo_sgp.py#L128-L161) | 已在连续六个 Atari 任务的 PPO 中，对 Adam 矩归一化后的更新作投影/缩放。论文还展示先投影原梯度再送入 Adam 的遗忘反例。作者代码先算 `grad_mod`，再变换、写入参数。 | 这是“continual PPO + Adam 后投影”的直接先例，不能声称首次。作者实现对部分层作投影，其余参数仍正常更新，也提醒必须审计实际参数覆盖范围。 |
| [Functional Regularisation，ICLR 2020，§1–2](https://arxiv.org/pdf/1901.11356)；[Policy Consolidation，ICML 2019，§2.3/3](https://proceedings.mlr.press/v97/kaplanis19a/kaplanis19a.pdf) | 前者保存诱导输入处的函数后验，以 KL 项保持函数；后者在 PPO 相关目标中用多时间尺度历史自身策略的 KL 正则防遗忘。 | “功能空间保持”“PPO 保持历史策略”均非空白。软惩罚与硬样本约束应分开比较；两者都不能自动推出逐任务安全到达。 |
| [CPO，ICML 2017，§3/5–6](https://proceedings.mlr.press/v70/achiam17a/achiam17a.pdf)；[PCPO，ICLR 2020，§3](https://arxiv.org/pdf/2010.03152) | CPO 在 CMDP 期望成本与策略散度下推导约束更新；实际实现用近似和回溯检验。PCPO 明确先作回报改进，再把策略投回约束集合。 | “先 PPO/策略改进、再作约束修正”也不是新范式。其成本/散度假设与 Stage 单历史动作半空间不同，不能移植其安全界。CPO 本文也明确承认近似会产生不可行迭代。 |

最新检索另出现题名 *Continual Learning in Agentic RL via Success-Constrained Policy Gradient Projection* 的线索，[OpenReview 原页](https://openreview.net/forum?id=PFA8W0xyAc)和[原 PDF](https://openreview.net/pdf?id=PFA8W0xyAc)在本次访问中均要求浏览器验证，公开 API 返回 403。未据二手转载确认其方法、数值或投稿状态，未把它用于已核实结论；正式新颖性论证仍需补核这个直接相关线索。本次检索不声称穷尽文献。

## 可实施的机制设计建议（推导建议，尚未实验）

1. **先锁定最终参数自由度。** 若部署合同要求 drive 保持 W，固定 drive 与其他冻结参数，只允许 steer 子集 `S` 改变。动作约束、Jacobian、距离度量及求解都使用同一个 `S`。联合解后删除 drive 分量，一般不会仍在原约束集合内；应直接在受限集合求解。若受限子集不能满足目标，记录受限求解失败，不能临时借 drive 达标再还原。

2. **把执行动作函数写进合同。** 记 `aθ(h, ξ)` 为给定历史与噪声下，经实际循环状态重建、裁剪、精度转换后下发的命令。针对最终候选明确检查 drive 等式、steer 变化和 `nᵀ(aθ − a_target) ≥ 0`；如还要求完整动作距离，则另列距离条件。名义均值、裁剪前值、固定旧 hidden state 下的偏导，都不足以替代该读回。可微近似用于求方向，真正命令用于接受/拒绝；float32 转换与饱和区间不适合被假装成处处光滑函数。

3. **Adam 后投影的是实际提议位移。** 在步骤起点 `θk` 复制完整 Actor/Adam 状态，得到真实提议 `dA = θAdam − θk`。在最终子集内求与 `dA,S` 接近的可行更新，例如最小化 `½‖δ − dA,S‖M²`，约束训练专用旧成功历史的动作偏差，以及经过验证的后果方向条件。局部等式 `JS δ = 0` 可用 `δ = dA,S − JS⁺ JS dA,S`，但它仅消去所保留行空间的一阶项；有非零目标/已有偏差时必须使用相应右端项，不能仍套零空间式。该构造继承 OGD/Adam-GP，使用新的约束对象并不自动成为新算法。

4. **保护目标和修正目标分别声明。** 单个种子分叉的有效命令可定义局部后果约束，不能代替旧任务整体保持。旧锚点应来自保留的成功策略和预声明训练历史；若每步只保护当前策略而不约束到固定参考的累计偏差，长期仍可能漂移。保护错误失败命令与要求同处修正也可能互相冲突。线性化可行性、秩/截断误差、修正比例与真实非线性残差应分别报告；局部求解无解不能推出整个网络或任务无解。

5. **原范数界是资源/改动尺度界。** 当前 `make_d` 用 `R = ‖θW − θbehavior‖2` 限制从 W 出发的额外联合修正，即前一段 PPO 的联合参数位移范数。这不是 KL 界、命令偏差界、碰撞界，也不保证总位移仍不超过 R。改用 steer 范数、总有效步范数或 Adam 度量，都会改变方法定义，须提前锁定；不能默换尺度后宣称同条件比较。建议分报原 PPO 步、额外修正和最终总位移。

6. **最终接受检查与恢复必须完整。** 在最终 Actor 重建/所有冻结操作之后重算约束；不可行则拒绝，或只执行预声明有界求解。若后续继续学习，应保存明示的优化器状态规则：可像 Adam-GP 一样保留原梯度形成的矩，但下一步仍须重新约束。拒绝更新时参数、Adam 矩和步数一起回退；投影后的参数与原 Adam 矩的组合不能被描述成未经修改的标准 Adam 更新。导出再重载后重复合同检查。

若具体修正是在已完成 Adam 的 W 处开始，可把目标进一步缩成 **steer 子空间内的最小额外位移**，同时要求动作半空间达标，以及真实同批 clipped PPO 目标不低于 W。这两个线性化不等式可用至多两个约束的 active-set 小问题求解；各活跃集合、退化 Gram 和半径超界有固定处理，最后分别重算非线性动作与真实 clipped 目标。这里 active-set 解的是局部近似，PPO clipping 的分支变化与命令转换都可能使最终点失效，不能把局部 QP 可行当作真正两个约束已满足。[PPO 原文§3](https://arxiv.org/pdf/1707.06347)与[CPO 的回溯检查§6.1](https://proceedings.mlr.press/v70/achiam17a/achiam17a.pdf)说明了代理目标与最终近似误差应分别处理。

这个 PPO 非下降条件是**候选接受规则**：通过只说明在这批冻结样本上没有降低所测代理；失败只说明未满足这条保守规则。它既不是新任务安全到达的必要条件，也不是充分条件；代理下降不能推出闭环必败，代理上升也不能推出任务成功。与只修动作的版本比较时，加入第二约束是一项明确方法变化，可能拒绝实际有用的修正，必须记录这一可塑性代价。

## 证据与新颖性的边界

固定历史的动作不变或有向进展达标，只是样本上的函数约束。闭环中动作改变会带来新观测、循环状态和后续动作分布。[TaSIL 的闭环界](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf)还需专家增量输入到状态稳定性等条件，不能据此把当前小动作误差提升成 Stage 安全保证。Stage 的[既有 T285 反例](../../long_distance_20261101/T285_FINDINGS.md)也已说明稀疏锚点动作近似保持仍可在旧任务闭环接触。

后续有界验证应分别回答三个问题：最终部署合同是否通过；同父模型/同真实 PPO 批次和 Adam 状态下，旧任务是否少丢；新任务是否仍能安全到达。需要匹配回放与计算的 W/U、等最终有效位移范数对照，以及必要的既有投影方法对照；全部候选冻结后分别做旧/新任务原 reset 完整自主闭环。训练锚点、反复曝光开发面板和独立留出不能混称泛化。若基线本身未遗忘，报告“本批无抗遗忘区分力”，不通过扩大面板或重挑种子追求显著性。

可研究的具体问题是：**在 Stage 自身循环历史、原生动作转换和受限最终头部中，经过真实闭环后果验证的动作约束，是否较匹配控制同时保住旧能力并留下新能力。** 修复参数子集/部署读回不一致属于必要的机制正确性；PPO、后 Adam 投影、函数保持、最小范数修正的组合本身已有强先例。目前没有独立跨批/跨场景证据支持原创算法、抗遗忘有效或安全保证的结论。本文不构成新实验授权。
