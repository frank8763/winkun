# 单人运动干预与配对训练的依据及反例

2026 年 12 月 15 日。采集前核对。[上轮的失效分析](NEXT_AFTER_T990.md) · [同前缀干预的先例](T990_TIMING_SOURCES.md)

[Fan 等，NeurIPS 2017，第 2 页图 1](https://proceedings.neurips.cc/paper_files/paper/2017/file/6c524f9d5d7027454a783c841250ba71-Paper.pdf#page=2)讨论取最大个体损失及其对离群样本的敏感性。这里每次只对同一几何、仅一个人改变速度的两个条件取最大误差，再平均所有物理配对。对每个起点用两个动作的代价差监督。复杂场景中某一端发生接触时风险可能饱和，硬最大也可能放大噪声或让容易端失去梯度，必须保留弱差、同向及反向的完整分母。

[Sagawa 等，ICLR 2020](https://arxiv.org/abs/1911.08731)给出过参数模型在训练组表现良好却无法改善最差组泛化的反例。[作者实现 loss.py](https://github.com/kohpangwei/group_DRO/blob/master/loss.py#L34-L64)计算各组损失再更新对抗权重。本次直接对各条配对取较大残差平方，不学习组权重。不称为复现 Group DRO，不主张最坏情况安全保证。布局整组留出，主对照只改损失聚合方式。

[Kahn 等，CoRL 2018](https://proceedings.mlr.press/v87/kahn18a.html)采用动作条件预测并用于导航决策。[DRIP 项目](https://dont-risk-it-planner.github.io/)及[公开实现](https://github.com/dont-risk-it-planner/drip/blob/main/models/stochastic_risk.py#L421-L458)含对候选轨迹的风险比较与排序。代码存在不代表所有论文试验均启用了该项。动作条件、最大损失和配对比较均有先例。所检验的具体区别在于只用训练场里单人速度干预配对、学习固定续行下一拍驱动的有符号代价差。部署只保留端到端策略。没有在本轮场景实测这些外部算法，不能据此主张首创或优越性。

前后两人同时改变速度时，只靠整体快慢类别就能解释 [T990](T990_TIMING_RESULTS.md) 的方向。此次固定另一人的整条轨迹，按单人变化建立四种配对。补偿段使行人在 0 和 1 秒的世界坐标一致，但改变其速度必然同时改变到达时刻，车辆历史也可能不同。该设计检验成组运动信息的价值，不能据此断言网络显式恢复了单人速度或意图。
