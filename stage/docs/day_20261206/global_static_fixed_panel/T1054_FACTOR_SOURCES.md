# T1053–1055 研究依据与反例

2026-12-17。核对范围为下列论文的作者摘要、会议信息及作者仓库 README 和 core/get_lhat.py 的 main 版本，未逐篇阅读全文。只借用问题和对照设计，未复制或安装作者代码。

- [Papadopoulos、Vovk、Gammerman，arXiv 1401.3880](https://arxiv.org/abs/1401.3880) 用近邻刻画局部难度。本轮固定每布局一个近邻，用同臂过去误差的局部均方根表征不确定性，原点预测保持不变。
- [Angelopoulos 等，Conformal Risk Control](https://arxiv.org/abs/2208.02814) 和[作者实现](https://github.com/aangelopoulos/conformal-risk/blob/main/core/get_lhat.py)按单调损失校准共同参数。本轮仅求在开发批阻止所有已知误放的经验边界，不使用其有限样本结论。[Barber 等](https://arxiv.org/abs/1903.04684)讨论无分布假设条件覆盖的局限。少数错误、分叉时刻变化、同一布局多重相关和压力抽样均可能使迁移失效。
- [Liang 等，L4DC 2026](https://proceedings.mlr.press/v331/liang26a.html)采用两级规划和自适应预测。[Gupta 等，Social GAN](https://arxiv.org/abs/1803.10892)讨论给定历史下的多种未来。本轮不引入环境地图、行人真值、规划器或新网络，不把其结果当同预算基准。这些论文未在相同的 270°、48 束、120 维局部观测，0.2 秒决策、0.002 秒物理步和四臂规定干预下与本项目同场对照。
- [T1052](T1052_BALANCED_RESULTS.md) 的 L48/L50 属同一后人配对，两臂减驱后均因前人净空不足而误放。固定 7.957 mm 留量清除两例但损失 17 个安全臂次。若动态方法只优于这个旧值，不能归功于局部尺度。[T1049](T1049_RESPONSE_RESULTS.md) 曾有 3 个反转对，后人均为加速。[T1050](T1050_ATTRIBUTION_RESULTS.md)表明正负侧的改善有差异。按预先规定横距分层改变到达时间，保留所有配对，不将按设计加压的频率外推到一般场景。
