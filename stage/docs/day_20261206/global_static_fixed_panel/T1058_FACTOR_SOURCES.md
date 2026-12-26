# T1057–1059 的证据边界

- [Kahn 等，Composable Action-Conditioned Predictors](https://arxiv.org/abs/1810.07167) 给出机器人行动条件下未来结果学习的先例。本轮只比较两个预定后缀，没有在线搜索或规划。
- [Sootla 等，Saute RL](https://proceedings.mlr.press/v162/sootla22a.html) 提供把历史约束信息放入状态的先例。本轮显式区分已经发生的不足和未来不足，不声称复现其安全强化学习或保证。
- [Romano 等，Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222) 讨论随样本变化的预测区间。本轮以留布局误差和杠杆值给出经验留量，不是该文的分位数回归或有限样本保证。
- [Ovadia 等，数据偏移下的预测不确定性](https://arxiv.org/abs/1906.02530) 提醒分布变化可能破坏校准。保留外批反例和独立压力条件，不能从内部校准外推。
- [T1055](T1055_UNCERTAINTY_RESULTS.md) 中五个后人反转均两臂都达标。[T1056](T1056_ORDER_RESULTS.md) 中旧分数的单调边界不能同时解决跨批误放和漏保。因而必须单列仅有一个动作达标的互换，并报告无支持。三例和旧批已参与设计，不再当独立测试。局部新假设仅为分人、分时段估计能否改变这组错误，残差回归、圆拟合、留一验证均不作为首创。
