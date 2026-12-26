# 训练期动作条件记忆差分的依据与反例

2026 年 12 月 15 日，采集前核对，适用于 T997 与 T998。沿用[前次监督及策略学习边界](T994_EFFECT_SOURCES.md)。

[Li 等，TEA](https://arxiv.org/abs/2004.01398)使用特征时差刻画局部运动。[作者实现 MEModule](https://github.com/Phoenix1327/tea-action-recognition/blob/master/ops/tea50_8f.py#L21-L100)对变换后的特征做跨时刻差分并形成通道激励。其对象是视频识别。这里的差分只读已经发生的两次 GRU 状态，乘以被评估的候选驱动，用于训练期预测风险差。没有使用未来观测，不能据先例断言差分能还原行人速度或控制更安全。

[Feichtenhofer 等，SlowFast](https://arxiv.org/abs/1812.03982)及[作者实现 FuseFastToSlow](https://github.com/facebookresearch/SlowFast/blob/main/slowfast/models/video_model_builder.py#L105-L180)分别处理不同时间分辨率的信号并融合。这里没有第二条编码网络，只有一条记忆序列和一个固定时差。已有工作支持检验运动信息的价值，不支持把时差本身作为首创。

[实际反例](NEXT_AFTER_T994.md)中，有序分支的反向双中为 0/84，打乱历史反而有 8/84，后者总体误差更高。反向配对里 84/84 的末帧状态随历史扫描改变，但历史扫描贡献的 RMS 仅为真实响应的 4.04%。因此除方向外必须同时审查错误、幅度和保留。差分可能放大本车运动和遮挡跳变，或消除稳定几何信息。即使通过也只能说明离线预测改善。
