# T974　多时段监督与真实代价纠偏的依据

2026-12-15，登记前查阅。问题是把冻结策略接回后的风险单独作为监督，能否保住更多真实安全的动作，同时不放行危险动作。只为训练场方法检验，不移植外部数据、模型或控制器。

- Dosovitskiy 与 Koltun 的 [Learning to Act by Predicting the Future](https://arxiv.org/pdf/1611.01779) 第 3 页及表 4 已有按动作预测多个未来时刻测量变化、对比时间范围的先例。[作者实现 FutureTargetMaker](https://raw.githubusercontent.com/isl-org/DirectFuturePrediction/master/DFP/future_target_maker.py) 第 52–81 行检查回合编号，测量可用 NaN 或末次有效值处理越过回合的目标，回报另行填充。仅核源码 master 页面，未锁提交或运行。这里的输出是交还两侧的区间最小净空，保持期终止时续行不可观测。训练第二项采用显式掩码，两组都不用最后一次距离填补。推理不能读取是否续行的真值。
- Kahn 等的 [BADGR](https://arxiv.org/pdf/2002.05700) 第 4 页图 5 和训练目标段，利用动作序列预测多种后果，由规划器选动作。说明动作条件预测已有先例。此处拒绝在线搜索和选分支，未核该系统代码或复跑其基线。
- [T973 的同束差分及作者代码核对](T973_MOTION_SOURCES.md)中已列激光差分先例。两个对照使用同一有序变化核，时间顺序的增益未被此前的对照验证。多时段、动作条件和差分均不能单独作为首创。
- [The Mirage of Action-Dependent Baselines in Reinforcement Learning](https://proceedings.mlr.press/v80/tucker18a.html) 的方差分解与复核表明，依赖动作的基线未必降低方差。即使绝对净空预测通过，也还需独立采样验证一拍控制效应及真实代价梯度，参见[本地梯度推导](PAIRED_COST_GRADIENT_DRAFT.md)。本轮不估计真实策略梯度。

## 预先保留的反例

[交还后低净空](NEXT_AFTER_T973.md)是研究动机，不用旧记录训练、校准或挑选新几何。即使给定历史和动作，两个等概率后果若分别为 (2,10) 和 (10,2) cm，两个时段条件均值的最小值为 6 cm，真实最低值一直为 2 cm。且进入续行的记录经过生存筛选，第二个输出并不代表所有动作的无条件风险。故只用串联后的实际误放、保留及分组结果作主判断。局部误差或单段预测提高，不足以支持闭环策略更新。
