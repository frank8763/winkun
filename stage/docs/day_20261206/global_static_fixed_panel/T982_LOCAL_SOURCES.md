# T982　从实测单拍差到循环策略更新

2026-12-15。登记前核读一手摘要和作者实现，未移植代码或外部权重。

- [Schulman 等，ICML 2015](https://proceedings.mlr.press/v37/schulman15.html) 提出信赖域策略优化。[OpenAI Spinning Up 的 TRPO 实现](https://github.com/openai/spinningup/blob/master/spinup/algos/tf1/trpo/trpo.py#L246-L314)的 master 版本核到 Hessian 向量积阻尼、共轭梯度、按目标散度缩步和回溯接受。这里在固定历史上精确构造高斯均值的局部雅可比和阻尼系统，统一缩步，不搜索线长。局部均值改变不等于整条路径安全。
- [Achiam 等，ICML 2017](https://proceedings.mlr.press/v70/achiam17a.html) 提出了受约束更新。[Mestres 等，L4DC 2025](https://proceedings.mlr.press/v283/mestres25a.html) 讨论梯度流与约束优化。这里约束的是新增风险项对训练历史平均输出的一阶影响，不能用上述工作证明本算法满足碰撞约束。通用投影和信赖域不作为新颖性主张。原作与本车的局部传感、外生行人、5 Hz、原生非全向控制、2 ms 净空采样和固定短程面板均不构成同场复现。
- [T979](T979_POLICY_RESULTS.md) 训练后首拍驱动在 32/32 个起点减小，同时后紧共同到达净空下降。[T980](T980_LOCAL_RESULTS.md) 确认同一历史下动作有时能改变安全结果。[T981](T981_CONTRAST_RESULTS.md) 的折外预测反而增大梯度离差。故不接入预测，直接检验统一风险偏移是否掩盖了场景差异。反例为所有场景均需要减速时，限制平均变化会损害安全。另一风险来自局部梯度只针对第六拍，网络权重改变却作用于全部决策。保留未约束代价组与冻结组，并在全新起点报告丢失。
