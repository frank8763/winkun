# 首次越线监督的依据与可推翻的假设

2026-12-15，登记前核对。只读资料，未复制或执行外部实现，未借用训练集、基准或权重。

- [Gensheimer 与 Narasimhan，v3](https://arxiv.org/abs/1805.00917)的摘要及[作者 Keras 实现](https://raw.githubusercontent.com/MGensheimer/nnet-survival/master/nnet_survival.py)的 surv_likelihood 和 make_surv_array 分开编码有记录的生存时段与首次事件。所阅 master 未锁提交。借鉴事件后不再把个体视为仍在风险集的做法。原作是离散时间生存分析，使用似然训练。这里是两个车体净空区间，连续净空损失仍保留，额外事件损失只计算到首次越线。不能据此声称有校准概率。
- [Kahn 等，v1](https://arxiv.org/abs/1702.01182)摘要已有基于原始感知预测碰撞风险和不确定性并改变速度的先例。四旋翼与遥控车的模型式决策与本研究匹配的三包激光、非全向底盘、固定干预和终止规则不同。此处没有在线搜索，诊断模型不部署。
- [Tucker 等，ICML 2018](https://proceedings.mlr.press/v80/tucker18a.html)摘要报告动作基线在其复核任务中没有预期方差收益。[本项目上轮](T976_FEASIBLE_RESULTS.md)的共同项还精确保留了同历史的动作差。现检验不同动作、时段的标签是否改善跨起点分离。反例是没有有效回波的两个场景可能拥有相同输入和不同后果，二元化还会放大阈值附近噪声。判别改善也不能证明连续动作导数有效。
