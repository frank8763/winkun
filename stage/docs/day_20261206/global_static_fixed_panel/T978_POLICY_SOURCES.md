# T978　实测风险的时间归因

2026-12-15，登记前核对。独立于 T977 的检验结果预先选择问题。部署只使用单个神经网络。未引入第三方代码、数据或教师。

- [Zhao 等，TMLR 2024，第 5 页](https://openreview.net/pdf/620ac023104737fc1c539239e85df2e1c42cb8de.pdf#page=5)和[作者代码 scpo.py](https://github.com/intelligent-control-lab/StateWise_Constrained_Policy_Optimization/blob/main/scpo.py#L553-L618)已有累计最大代价及其增量，初始化和结束时清零。所阅 main 为 MIT 仓库，未锁提交。当前将每个前后冲突的真实净空转成有界代价，再把剩余增量用于同起点成对梯度。运行时不把真值峰值输入 Actor，没有 SCPO 的约束求解与保证。峰值增量本身已有先例。
- [Spinning Up 的连续 PPO 代码](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py#L202-L217)用对数密度差、比率裁剪与较小代理值。核对 master 对应函数。这里沿用 [T965 采样与策略](T965_POLICY_PROTOCOL.md)，整轨循环反传、条件自回归密度、单批六轮、独立配对基线。没有学习值函数和 GAE，不能称复现标准 PPO。原作任务、感知、步长和更新预算均不作为本车的性能参照。
- [T965 结果](T965_POLICY_RESULTS.md)中分侧整轨惩罚与合并惩罚均未增加到达，反而丢掉两个过线前的安全到达。同一批样本上，后续动作还收到由先前动作造成的净空代价。将其扣除在采样策略附近仅改变基线，不能声称会自动改变真实期望梯度。[Tucker 等，ICML 2018](https://proceedings.mlr.press/v80/tucker18a.html)的反证也要求核查实际梯度和闭环后果。若净空只在末拍下降、配对差抵消、或碰撞截尾让早退看起来更安全，该项可能没有效果甚至有害。
- 四种离散干预和本次自回归样本都不提供独立单拍双抽样。未接入 [连续动作预测纠偏接口](ACTOR_LOCAL_RISK_INTERFACE.md)。T977 的校准、检验、模型均不进训练。将来若做预测增强，需在实测代价对照上另立检验。
