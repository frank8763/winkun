# T1023–T1025　先例、反例与方法边界

2026-12-16。依据 [F 全部错例](T1021_ALIGNMENT_RESULTS.md)、[短弧开发筛查](T1022_CHORD_RESULTS.md) 和 [C–F 汇总](PAPER_CF_RECOUNT.md)。F32 两个最近人均判断正确，净空差仍被反转。D 的真值最近列损失、E 的四边差分和 F 的角度积分都没有建立动作增益。此次保持原输入和回归不变，专门隔离同一起点两个动作的误差依赖。若对相关性建模无助于风险置信度，这一项应按失败报告。

- [多变量预报后处理与相关性保留，Monthly Weather Review 2022](https://journals.ametsoc.org/view/journals/mwre/150/3/MWR-D-21-0100.1.xml) 检索摘要。保留联合样本依赖为已有思想。此处自行编写按布局嵌套留出的四列残差经验分布，比较拆开动作的相同边际，没有使用气象数据或复现其算法。
- [Geifman 与 El-Yaniv，ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) 和 [作者仓库说明](https://github.com/geifmany/SelectiveNet)。采用在相同覆盖率比较错误的思想。这里没有额外训练拒绝网络。高信心小组可因主动排除难例而好看，故同时报全覆盖、弃判和安全分母。
- [Ovadia 等，2019，v2](https://arxiv.org/abs/1906.02530) 与 [How Safe Will I Be Given What I Saw?，2026，v3](https://arxiv.org/abs/2508.09346) 的摘要提供分布偏移下不确定性失准的反例与机器人安全概率研究背景。图像控制器与本项目 270° 射线、0.2 秒干预、T979 续行不同。本次既不借用额外观测，也不给出安全概率保证。独立控制器沿用 [T979](T979_POLICY_RESULTS.md) 的常规训练集、冻结不同目标权重，属于同架构的近域变化。合成测距误差不当作真实硬件分布。
- 仅查上述页面、摘要、作者仓库说明和项目原件，未照搬外部代码，未声称首创或穷尽。传感器、动作、统计与停止条件见 [协议](T1023_JOINT_PROTOCOL.md)。
