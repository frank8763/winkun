# T737：固定历史下PPO代理目标与部署退化的一手审查

日期：2026-11-26。**文本研究完成；不是训练审计、学习准入或launch收据。** 本文只读Stage文本与公开一手资料，只写本文；没有加载模型/NPZ、导入实验模块、执行forward、梯度、optimizer或native，没有写模型、数组或账本。父流程拟做的BC→model0固定数据forward比较不属于本文已执行工作；数值结论以父流程单独结果为准。T735过期的独立训练重建不恢复，不以T737补跑Adam。

## 结论

PPO-Clip没有硬KL或trust-region约束，也不保证有限次Adam后经验代理目标单调改善。如果固定同一批24条首轮rollout、相同旧logp、冻结优势、decision权重与完整历史，model0的`L_clip`低于BC，只能首先称为“首轮最终权重在该固定训练批上的PPO代理目标变差”。这是值得明确报告的优化结果，不能由“clip=.2所以不可能”否定，也不能直接归因为Value错误、GRU损坏或全部旧能力遗忘。T736已经证明这两个固定checkpoint在同12个训练起点上确定性safe由8/12降至0/12；两种证据回答不同问题。[T736结果](../t736/FINDINGS.md)、[T735接口审查](../t735/PRIMARY_REVIEW.md)。

## 一手依据

| 来源与实际读取范围 | 对本次解释的约束 |
|---|---|
| [PPO原论文v2 PDF，§2–§5、式7及Algorithm 1](https://arxiv.org/pdf/1707.06347) | 式7是逐样本clipped/unclipped项取最小；其悲观下界针对未裁剪代理，不是实际闭环回报保证。论文用同批数据多epoch优化，未给任意有限Adam步骤单调改善的承诺。 |
| [OpenAI Spinning Up PPO，Background/Key Equations](https://spinningup.openai.com/en/latest/algorithms/ppo.html) | 官方明确PPO-Clip无KL项、无约束；新策略仍可能离旧策略过远，因此该实现另用KL早停。移除继续获益的激励并不把所有ratio限制在区间内。 |
| [OpenAI Spinning Up PyTorch PPO作者源码，compute_loss_pi/update](https://raw.githubusercontent.com/openai/spinningup/master/spinup/algos/pytorch/ppo/ppo.py) | 计算`mean(old_logp-new_logp)`、ratio越界比例与loss变化；KL超过`1.5*target_kl`时停后续步。没有line search或每步接受回滚，不能把该早停当硬边界。 |

访问日均为2026-11-26。论文PDF本次读取上述章节，HTML转换为空壳；不声称复查所有实验。Spinning Up是OpenAI官方教育实现，源码为本次访问的master文本，未固定不可变commit、未运行作者实现；它不是本项目censored Gaussian/GRU密度实现的认证。密度、carry、示范监督合同沿用[T735一手审查](../t735/PRIMARY_REVIEW.md)。以下是结合Stage合同的推导。

## 固定数据比较必须保持的含义

令`r=exp(logq_current-logq_old)`，固定优势为A：`L_clip=mean(min(r*A,clip(r,.8,1.2)*A))`，训练`policy_loss=-L_clip`。旧BC行为本身应有r≈1；优势按同批decision居中后其初始均值应近0，须容许浮点误差。比较需保留原raw/atom与旧logp，逐回合从真实reset重算各checkpoint自己的carry；不得换成确定性clip动作的Gaussian PDF、更新分母或重算新优势后仍称同一目标。12条示范不是这24条随机rollout的on-policy样本。[T735合同](../t735/PLAN.md)、[T735审查](../t735/PRIMARY_REVIEW.md)。

应并列报告BC/model0的`L_clip`（或明确相反符号的loss）、未裁剪代理、同定义approxKL、clipfraction、ratio分布，以及12示范等回合平均执行动作loss。首轮优化的总Actor目标是`J=-L_clip+.1*L_demo`，不是单独最大化`L_clip`。因此单项恶化可能包含示范项的权衡；若J也高于初始，才说明最终点连这个固定经验组合目标也更差。T735的demo trace已经乘权，复算不能再乘一次。[计划](../t735/PLAN.md)、[learning.py中demo_loss/fit](../../../experiments/t735_plastic_acquisition/t735_learning.py)。

四次有限Adam步没有精确求解保证：参数耦合会改变其他样本，步长、动量与裁剪后的平坦区域也可能使最终点越过较好区域。即使组合目标变差，也不能仅凭两端点证明具体是哪一步、Adam状态错误或实现bug。原fit记录在optimizer.step前计算loss；最后一条epoch日志不能冒充第四步之后的重新评估。父流程的零更新终点forward能补这个观测，不能补原独立更新审计。[同一fit源码](../../../experiments/t735_plastic_acquisition/t735_learning.py)。

## KL、clipfraction与闭环占用不能混为一项

Spinning Up的approxKL是旧采样上`mean(logq_old-logq_new)`；有限样本估计可为负。它不是所有状态的最大KL，也不是完整轨迹或当前部署占用的硬界。clipfraction仅是ratio落在区间外的比例；它不同于“梯度实际被clip取消的比例”，后者还依赖优势符号。最好区分正优势且r>1.2、负优势且r<.8的平坦侧，以及相反方向的受罚侧。[作者compute_loss_pi源码](https://raw.githubusercontent.com/openai/spinningup/master/spinup/algos/pytorch/ppo/ppo.py)。

固定旧历史forward测量的是两个策略对同一因果输入的条件密度与动作变化；其后model0自己的闭环会改变状态、历史动作与carry的占用。旧批代理改善也不能保证确定性部署成功；旧批代理变差则不能被“只有部署分布偏移”完全解释，因为同数据上的差异已经可见。T736提供了部署端8→0的事实，但两端关联不能从中分离Value估计、标准化、示范冲突、有限优化、GRU参数变化或反馈放大。[T736审查](../t736/PRIMARY_REVIEW.md)、[T735审查](../t735/PRIMARY_REVIEW.md)。

当前仅一个训练seed；跨轮rollout seed不同不是多训练seed复验，精确重生是审计。旧403/完整174/另24原最终面板仍缺测，不能宣称全部旧能力遗忘、泛化失败或PPO本身被否定。T735保持FAILED、formal independent训练audit保持MISSING，T698与原始失败证据保留；本研究不启动优化器重建、新seed、消融或后续学习。[当前状态](../../RESEARCH_STATUS.md)、[T735结果](../t735/FINDINGS.md)。
