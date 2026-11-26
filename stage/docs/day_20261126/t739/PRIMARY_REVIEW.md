# T739：接受前损失与KL回查的限定建议

2026-11-26；Stage only；文献与既有源码只读审查。本文没有加载模型/NPZ、执行forward/gradient/optimizer/native、改账本或注册启动。**唯一建议是把既有T211/T216接受前回查机制适配到T738的完整GRU与当前动作密度，作一次匹配的首块工程资格检查；它不是新方法，也不是遗忘修复承诺。** 当前仅形成草案，须另锁预算与授权窗口。

## 证据先于方法选择

[T738结果](../t738/PAIRED_RESULTS.json)及[总结](../t738/FINDINGS.md)：同12个已暴露训练起点，BC 8/12、继承BC Adam的四步控制0/12、重置Actor Adam四步7/12；reset相对BC新增2项、丢3项，其中2碰撞。首步组合经验损失从0.000004571升至0.0930886，旧样本KL代理0.148117、latent Gaussian KL 0.152752；四步末组合损失0.0415168、KL代理0.088037。reset明显改变结果，仍未提供稳定优化或抗遗忘证据。原T735训练独立audit缺测保持缺测，T738新分支审计不能补原缺口。

此机制已有多层历史，不能说“从未尝试”：

- [T210补充原型](../../../tools/check_t210_guard.py)对既有提案作KL缩步，事后选1/8；toy验证非空Adam拒绝/异常完整恢复。该原型自身明确没有完整目标改善检查或在线集成。
- **[T211实际在线结果](../../results_20261031_guarded_progress/findings.md)**及[learner](../../../experiments/t211_guarded_progress/learner.py)已经检查整批正则PPO目标改善、行为KL .01、父锚点KL/MSE，使用有界Adam提案缩步与完整回退。两臂接受3/7和8/12提案，旧七项保住，LEFT仍各0/16训练到达；后两轮0接受。最小1/64仍改善目标且行为KL通过的拒绝，多由固定父锚点约束造成。不能把缩步视为发现新技能的方法。
- [T216](../../results_20261031_left_resolution/findings.md)移除旧保持，仍保留每批目标改善/KL/Adam回退；12次Actor更新、实际8训练回合仍0安全到达。不能以“放开保持就会学会”解释失败，也不把原计划12回合冒充完成。
- [T674](../../weekend_20261120_23/t674/FINDINGS.md)线性投影/KKT正确，但真实非线性旧指标仍下降，field方向也失败。[T678](../../weekend_20261120_23/t678/FINDINGS.md)出现有限随机样本surrogate为正而确定性旧成功丢失的直接反例。这两项阻止把局部可行或经验目标提高写成闭环保持保证。

因此，重做的唯一信息增量是：**在T738相同BC边界、reset Adam、固定首24条rollout/12条demo、四次Actor机会、同Value路径下，阻止已经实测的首步目标恶化及大分布跳跃，是否改变最终同12项结果。** 这是当前完整GRU/新动作法则下的匹配资格检查，不是重启T211/T216或再次证明其机制新颖。若没有可接受更新，说明此批数据/方向/预算下该工程方案未取得有效步；若接受且闭环仍退化，说明稳定代理不足以解决当前保持问题。两种失败都不加步长/seed/轮次网格救。

## 一手依据与选择

[TRPO原论文](https://arxiv.org/abs/1502.05477)区分理论程序与实际算法近似；本次只读取论文入口摘要，未声称通读全文。直接核对[OpenAI Spinning Up作者源码](https://spinningup.openai.com/en/latest/_modules/spinup/algos/tf1/trpo/trpo.html)的update段：以固定样本计算提案，回查经验loss及KL，穷尽预定搜索失败则恢复旧参数；自然梯度方向来自CG/Hessian向量积。该实现的Actor没有Adam，不能引用它声称已经保证Adam状态事务。这里只采用其“接受前实测”原则。

选**Adam提案有界缩步**，暂不换成经典TRPO：后者同时改变方向/曲率求解和实现成本，不能直接回答当前reset Adam四步何以升高同批目标；当前完整GRU与截断/边界质量动作法则也需要单独验证Fisher及求解合同。本文不宣称TRPO不适用或Adam更优。没有复制作者代码，后续实现如复制需单列版本/许可证。

## 唯一候选合同（尚未实施）

1. 从T738完全相同BC边界及空Actor Adam开始；Actor全87,780可塑参数、固定buffer、24条完整历史、12demo、advantage/oldlogp、lr/clip/.1demo权重、四次机会及Value四步均沿原合同。原T738控制按SHA复用，不再训练控制。Value仍使用原pre-update detached features与固定targets，接受回查不得重拟合优势。
2. 每次先在**当前接受参数**重算整批 `L = PPO_clipped_loss + .1 * demo_loss` 与梯度。一次Adam调用只产生一个提案；固定依次试 `1, 1/2, 1/4, 1/8, 1/16, 1/32, 1/64` 的参数插值，每个候选仅no-grad完整历史回查，不能把七个候选变成七次Adam。接受第一个同时有限、`L_candidate <= L_before - 1e-10`、固定KL门通过者。1e-10是草案数值阈值，须预检确认同算术重测误差足够小后锁定，不准看结果后调整。
3. KL门建议使用固定sigma latent Gaussian的解析old||candidate KL：每条完整rollout决策均值，再对每个task取其两条rollout均值；**所有task均<=.01**，同时检查相对该步起点及固定BC块起点两种reference。后一项防四个小步累积绕开单步门。threshold及聚合方式事前锁定；报告全局/每task均值与max决策KL，不把task均值称逐状态上界。此门没有旧403状态覆盖，不能叫old403保持。
4. 在proposal前深拷贝整个Actor state_dict及完整Adam state_dict。接受插值参数时，保留这**一次原梯度**产生的Adam moments/step，标明这是缩放该提案的有效位移；不得插值moment或额外递增step。全部拒绝或异常则参数/buffers、moments、step、param_groups逐位恢复；拒绝后停止Actor块，Value按固定路径完成，最终是最后接受参数（可能仍BC），不能换成中间native最优。原[guard实现](../../../experiments/native_update_guard.py)已有此语义，但当前完整GRU加载/参数顺序仍需独立合同。PyTorch官方说明[state_dict不含参数且按参数组顺序匹配](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.state_dict.html)，因此参数与optimizer必须分别快照和核验。
5. 所有proposal调用、拒绝调用、保留更新及forward开销独立计数；live/shadow/independent分别给足最坏四次Adam及每次七候选成本。完整24+12序列重算按上界计，不能沿用T738原墙钟估算。回滚分支需覆盖非空moment、全部拒绝、异常、第二步拒绝后重新加载；模型、optimizer与固定buffers逐位比对。这里只提出合同，没有执行这些检查。
6. 事前只验最终候选的同12起点12fresh+12exact；safe/collision/timeout和相对BC的逐ID新增/丢失完整列出。不得依验收挑factor/checkpoint，exact不增独立样本。资格可行至少要求有非零接受位移、所有保留步骤满足门及独立状态审计；闭环结果再独立报告，7/12改善或8/12保持也不等于旧403/泛化通过。T698不替换。

## GRU与密度的关键限定

[T735完整history实现](../../../experiments/t735_plastic_acquisition/t735_learning.py)从每条history首端重算GRU，再只在有ownership资格的suffix计score，同时保留prefix对hidden的影响；T738沿用该路径。候选评估必须对候选参数重算完整history，不能把BC记录hidden当候选hidden或截短burn-in。latent Gaussian均值差公式在相同完整观测/动作历史条件和固定sigma下可直接计算，不需要Fisher或额外采样，成本主要是重复完整forward。

当前[密度函数](../../../experiments/t441_joint_actor_critic/t441_learning.py)含边界atom的尾概率及内部密度，不能借用T210/T211的**截断后重新归一化Gaussian**解析KL。经验PPO ratio应继续用现有censored/coarsened法则。`mean((ratio-1)-logratio)`只作样本估计诊断，不能当解析上界；ratio clip fraction也不是KL界。

数学推论（不是此次实测）：同一确定性clip/量化映射作用于旧/新latent样本时，执行分布KL不超过latent KL，因此latent门是该条件分布的保守控制；但只覆盖存储history上的均值。新策略闭环访问的新history、确定性mode轨迹、碰撞和任务成功没有由此得到保证，也未给出完整轨迹KL或回报单调性证明。T678已经展示这一证据边界。

本审查止于这一个工程资格建议；无新模型、无训练/物理启动、无账本更改。若后续计算/时间预算不能容纳完整GRU七候选与三角色审计，就停止准备，不能以缓存旧hidden或省略独立审计代替。
