# T735：成功经验辅助、可训练GRU获取参考的一手审查

日期：2026-11-26。**PREPARATION_ONLY；不是注册、梯度准入或launch收据。** 本文只读Stage文本源码及公开一手论文/作者代码；未加载模型/NPZ，未导入实验模块，未执行forward、梯度、optimizer或native，未修改科学代码与账本。只写本文。没有读取Phase研究资料。既有17:00停止学习、20:15停止native、21:00全停及更早截止继续有效；没有新夜间窗口授权。

审查依据为仓库AGENTS、当前RESEARCH_STATUS及[路线审查](../../review_20261126/PRIMARY_ROUTE_REVIEW.md)、[获取合同](../../review_20261126/ACQUISITION_CONTRACT.md)、[路线图](../../review_20261126/ROADMAP.md)。这是对单一工程获取候选的支持和限制，不是新算法、新颖性认证、超参数验证或成功保证。

## 结论

既有成功轨迹先作有限监督初始化，再用学生自身闭环反馈做on-policy学习，是已有方法支持的获取参考。DAPG原文直接支持这一总体顺序，也明确BC本身可能因状态分布偏移失败。项目拟采用的执行动作可行集监督、iid censored Gaussian PPO与完整学生GRU重算，**并不是DAPG的NPG/示范score实现复现**。在固定B0部署容量、解冻既有encoder/GRU/读出、无旧保持项的条件下，其结果只能检验整个获取包的有限可行性，不能分别归因于记忆、初始化或示范。

## 一手证据与反证

| 来源；实际读取范围 | 支持与限制 |
|---|---|
| [Rajeswaran等，DAPG，RSS2018，§IV-C/§V](https://arxiv.org/html/1709.10087) | 先以示范BC初始化，再把示范项加入实际策略梯度；论文报告克隆策略通常本身不成功，指出示范状态与自身状态的分布偏移。支持把监督当探索信息，不支持监督误差下降即闭环学会。原任务是灵巧手，不能迁移其成功率或预算结论。 |
| [作者mjrl/algos/dapg.py，train_from_paths](https://raw.githubusercontent.com/aravindr93/mjrl/master/mjrl/algos/dapg.py) | fresh优势与示范样本拼接；示范权重`lam_0 * lam_1**iter_count`，随后flat_vpg、Fisher/HVP、CG自然梯度。几何衰减有先例；用PPO和执行动作回归替换这些部件属于工程适配，不能沿用DAPG精确复现标签。 |
| [同作者behavior_cloning.py，loss/mse_loss/mle_loss](https://raw.githubusercontent.com/aravindr93/mjrl/master/mjrl/algos/behavior_cloning.py) | BC支持MSE和MLE，默认MSE，Adam优化policy.trainable_params。作者代码并不要求所有示范一定走Gaussian MLE；但其随机抽取独立状态的实现没有解决本项目可变GRU的全历史梯度问题。 |
| [Schulman等，PPO原论文](https://arxiv.org/abs/1707.06347)；[维护团队RecurrentPPO源码，collect_rollouts/train](https://sb3-contrib.readthedocs.io/en/master/_modules/sb3_contrib/ppo_recurrent/ppo_recurrent.html) | PPO用采样后的旧logp构造ratio并多epoch优化。该recurrent实现采样时无梯度，训练时重算特征/策略，应用padding mask；Box动作可先采样raw再裁剪发送环境。该代码是SB3维护团队实现，不是PPO论文作者的GRU复现。 |
| [SB3作者recurrent buffers.py，_get_samples](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/master/sb3_contrib/common/recurrent/buffers.py)；[policies.py，_process_sequence/evaluate_actions](https://sb3-contrib.readthedocs.io/en/master/_modules/sb3_contrib/common/recurrent/policies.html) | minibatch序列起点取已存rollout hidden，按episode_start重置；actor的特征与LSTM具有可求导训练路径。这是可训练递归PPO实例，也直接反驳“用了recurrent PPO就自动从真实reset重算当前完整carry/完整BPTT”。该实现用LSTM，不能算本项目GRU验证。 |
| [Pleines等作者recurrent-ppo-truncated-bptt README](https://raw.githubusercontent.com/MarcoMeter/recurrent-ppo-truncated-bptt/main/README.md)；[buffer.py，prepare_batch_dict](https://raw.githubusercontent.com/MarcoMeter/recurrent-ppo-truncated-bptt/main/buffer.py)；[trainer.py，采样与训练](https://raw.githubusercontent.com/MarcoMeter/recurrent-ppo-truncated-bptt/main/trainer.py) | 作者实现明确支持GRU/LSTM及truncated BPTT；存rollout hidden、拆分序列、保留序列首hidden并mask padding。它说明截断是明确实现选择，不是完整历史梯度。动作分支采用离散采样，不能作为Stage连续动作密度合同。 |

访问日均为2026-11-26；代码为当日`master/main`或文档`master`文本，**未固定不可变commit、未下载完整依赖环境或运行作者实现**。Memory Gym论文OpenReview页遇浏览器验证，本次未读取其正文，未用其论文结果背书；只审查作者仓库所见实现。PPO HTML正文转换为空壳，本次只用其摘要说明和明确读取的团队源码，不声称完成PPO全文复审。

## 当前学生carry与梯度范围：两个分别成立的条件

以下为结合源码的实现推导，不是上述论文给本项目的定理。令固定因果观测序列为`x[0:T]`，其中历史动作必须是实际已执行命令；学生当前参数为θ：

`h[-1]=0; h[t]=GRUθ(encoderθ(x[t]), h[t-1]); μθ[t]=readoutθ(h[t], normalized(x[t]))`。

每次Actor优化之前，都要从该回合真实reset及完整因果历史重算当前θ自己的h。旧教师hidden或上个epoch缓存h只能用于历史原件核验，不能直接成为当前学生carry。监督使用示范观测历史重算的是“学生在示范历史下的carry”，不是学生自身闭环占用；只有fresh学生回合才提供后者。

1. **前向carry准确性**：从reset重算全部prefix可恢复当前θ对该固定历史的hidden。有限burn-in没有自动等价性；示范hidden不属于当前学生。
2. **梯度范围**：从reset建图、跨全序列保持图并一次backward，才包含既定历史范围内encoder/GRU的完整BPTT。`no_grad`重算prefix后detach，虽可有准确前向carry，仍没有prefix梯度；chunk首hidden缓存还会在参数变化后产生前向陈旧。完整序列loss也不能弥补中间detach。

因此“每epoch重算”须包含该epoch每次参数更新后的重算；若将来每epoch多个Actor step，不能只epoch开始缓存一次。可以按完整回合分次backward累计梯度，最后统一一步optimizer；这保留跨该回合全历史梯度并降低同时持有多个回合图的峰值。若实际预算迫使截断，须事前改合同，写清窗口、burn-in、detach和近似，不可静默切换。

本项目[t717_learning.py](../../../experiments/t717_onpolicy_recovery/t717_learning.py)的`features`在no_grad下缓存f/base，再仅训练replay_head；它对冻结骨干合同成立，不能直接用于本候选的全可塑性。[speed_actor.Actor.sequence](../../../experiments/t496_neural_speed_profile/speed_actor.py)的完整历史调用仍需由父流程确认真实继承路径，文本可求导不代替逐张量梯度证据。

## iid条件密度、边界质量与float32语义

父流程拟保留`σ=(.2,.2)`、独立Gaussian raw探索：`u[t]=μθ(H[t])+σ ε[t]`，ε iid标准正态；执行`a[t]=float32(clip(u[t],-1,1))`。`H[t]`是因果历史，h是θ相关的确定性计算结果；即使噪声iid，μ仍依赖历史。无需引入AR previous-mean项；如果改成相关噪声，下面公式即不能直接沿用。

[t441_learning.density](../../../experiments/t441_joint_actor_critic/t441_learning.py)采用阈值`e=(1+nextafter(float32(1),0))/2`，不是机械用1。定义增强的混合随机变量：内部保留连续raw u；`u<=-e`仅保留负边界标签，`u>=e`仅保留正边界标签。每维条件log密度/质量为：

```
内部： -.5*((u-μ)/σ)^2 - logσ - .5*log(2π)
负边界： log Φ((-e-μ)/σ)
正边界： log Φ((μ-e)/σ)
```

两维相加，跨时间按条件链分解。这是对上述**增强混合变量**的精确定义：内部用Lebesgue密度，边界用tail probability。它不是所有float32内部命令的离散PMF；后者需每个舍入bin的Gaussian区间积分。环境是增强变量经确定映射得到命令，tail内所有raw对应同边界命令，因此合并tail可用于环境回报的score/重要性比。该说明依赖实际dispatch、atom与EDGE严格一致；舍入临界点/符号需真实实现检查。

PPO的`ratio=exp(log qθ(current μθ, stored raw/atom)-stored old_logp)`：采样raw/atom/旧logp作为固定数据；新μ必须重算当前完整学生history。首个更新前ratio应为1；后续不能覆盖旧logp。不得把stored raw替换成clip值后仍称同一密度，也不得把边界`±1`代入普通Gaussian PDF当概率。确定性示范与开发验收不具有这个随机行为logp，不能混进on-policy分母。上述为项目接口的数学解释，并非SB3或DAPG对本项目审计通过。

## 示范执行动作监督与权重

按[t446_learning.action_loss](../../../experiments/t446_plain_joint/t446_learning.py)的实际定义，确定性执行float32命令作监督标签：内部使用预测raw location与执行值的平方误差；正/负边界使用`relu(1-μ)^2`/`relu(1+μ)^2`。这里函数明确用1，而密度helper用舍入阈值e；该hinge要求进入clip饱和可行集合，是float32边界可行集合的略严格子集，不能称两者阈值完全相同。内部float32标签对应一小段raw区间，点误差是选取执行值作代表的代理，并非恢复唯一教师raw；边界hinge也不是Gaussian负log似然或成功概率。若要改为e须事前写入协议，不在本文静默替换原helper。

可采用有限BC后，RL阶段再加事前固定的`λ[k] L_demo`并衰减；这是受DAPG思路启发的监督正则，**不是DAPG示范score**。也可以只做BC然后纯fresh RL，但若合同已选持续示范衰减，不得运行中换解释。具体初始权重、衰减率、BC256/24采样块/4epoch等拟定数值均无本文文献验证。

必须一次锁定权重单位：按所有decision均值会让长回合权重大；每条回合先平均再对12任务平均则每任务等权；按native_counts加权对应物理时间，是另一目标。不能把这些归一化混作同一λ。演示只有成功库存也不能构造可信优势、成功概率或离策略PPO ratio。dev6不得参与梯度、权重选择或checkpoint选择。

## 工程门与解释边界

父流程准备的有限获取参考保持B0全部署2,783,560B，既有可训练神经参数拟87,780（含GRU37,248），固定几何buffer，无新中心/TaskID/教师路由。训练critic、Adam、全序列激活和独立重建另算，不因部署固定而免费。

预检至少区分：step/sequence前向等价、reset/padding边界、当前θ重算carry、全参数有限梯度与允许为零的任务情形、完整BPTT范围、mixed density/atom/float32、旧logp不变、奖励native clock/终态与行政删失、live-shadow-independent及optimizer resume。它们是代码正确性证据，不替代固定最终policy的训练12、dev6、旧403、新174、另24闭环结果。训练成功、低BC误差、论文中有效或审计PASS都不能代替获取门。

拟用完整折扣MC、原native gamma、PPO clip及训练专用Value应分别声明：不能静默换成安全indicator目标；critic用detach的preupdate特征只阻止其损失改Actor，并不使Actor的PG梯度完整性失效，但表征变化后critic可陈旧，有限预算效果需实测。该设计不等于论文已证最优baseline或无偏的所有PPO更新。

下一交付是一个容量/内存/更新/独立重建/最终验收/绝对deadline都能准入的单一协议；完整最坏成本不能在17:00前容纳时，只保留可审查准备成果，不能借文献支持延长窗口。失败保留原件，停止该配置，不自动换seed、权重、BPTT长度或追加更新。获取通过也仅进入路线图的后续共同可行性问题，不证明抗遗忘创新、未曝光泛化或论文层级。
