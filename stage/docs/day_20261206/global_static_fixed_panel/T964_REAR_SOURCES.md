# 后侧稀疏回波的可识别性

2026-12-15。问题来自 [T963](T963_RISK_RESULTS.md)。四分支同一历史下，模型偶尔可以猜对纵向偏好，仍可能把四个动作的安全余量全部高估。64 个训练起点均有后侧回波，决策当拍仅 23 个仍有。既有 [T950 跟踪器](../../../experiments/t817_direction_control/t950_tracking.py)允许一两束回波延续已建立的轨迹，不能靠它们创建轨迹。新检验只研究已采集的规定匀速、单个后侧圆柱是否能从早期稀疏射线恢复运动。决策时没有传感器真值身份、已知行人半径或未来位置。

- [Jia 等，DR-SPAAM，原论文第 2–4 页](https://arxiv.org/pdf/2004.14079#page=2)用空间注意和自回归特征聚合连续扫描。[原仓库说明](https://github.com/VisualComputingInstitute/DR-SPAAM-Detector)指向[作者维护版模型](https://github.com/VisualComputingInstitute/2D_lidar_person_detection/blob/master/dr_spaam/dr_spaam/model/dr_spaam.py#L163-L209)。读到记忆重置、邻域掩码和特征相似度。该工作支持跨帧聚合的动机，涉及行人检测和不同射线密度，不是本车净空或策略效果的证据。本次不引入预训练、图像或检测器。
- [Chernov 与 Lesort，圆与直线拟合，第 3、4 节](https://arxiv.org/pdf/cs/0301001#page=13)讨论小圆弧上拟合和迭代的不稳定性。静止圆弧与运动物体的观测不同，本次自写带正则的匀速圆残差拟合，在扫描局部坐标中补偿自车位移，同时估计中心、速度、半径。几束射线的拟合残差很小也可能外推错误。固定拒绝和回退规则，计入所有失败，不用仿真身份改善关联。三点不足以同时识别五个未知量。
- [Hu 与 Kang，2026 年预印本](https://arxiv.org/abs/2609.15167)区分预测分布、统计量及决策的约束。即使逐个样本 G = min(F,R)，给定观测时也只能保证 E[G] ≤ min(E[F],E[R])，不宜强制等号。[DC3，第 5 页](https://arxiv.org/pdf/2104.12225#page=5)与[作者程序](https://github.com/locuslab/DC3/blob/master/method.py#L265-L296)使用约束纠正。[Wickramasuriya 等](https://otext.robjhyndman.com/publications/nnmint/)报告过约束在不同层级的误差变化方向不同。T963 的 10 次漏警仅 2 次伴随跨线矛盾。本次不混入约束纠正，不把一致性等同于安全。
- [T963 原论文与源码核查](T963_RISK_SOURCES.md)进一步限定动作条件和策略续行的先例。没有引入以上任何第三方实现或权重。作者代码按检索日可见分支核查，未做外部模型重训。相关工作不代表穷尽，也不据此主张首创。

若同一传感和模型预算下的后侧运动表示无法减少后侧误差，或改善是以漏警增加为代价，本批不支持接入控制。训练内结果不能回写到冻结的 T963 留出，也不能替代新独立验证。
