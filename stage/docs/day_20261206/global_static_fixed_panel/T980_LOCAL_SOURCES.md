# T980　先验证单次动作能否改变后果

2026-12-15 登记前核读，范围限所列摘要、代码与片段。未移植第三方实现或引用外部性能数字。

- [T979](T979_POLICY_RESULTS.md) 将后侧近险训练覆盖从 4 提至 7 个起点，实际相减的险情与安全到达配对降至一对。各抽从头到尾探索，不能分离某个决策的作用。这里冻结原分布实测安全对照 C，在完全相同的车载历史上独立抽取连续动作，之后均由原策略无噪声续行。没有把较好分支指定为教学动作。
- [OpenAI Spinning Up 高斯实现](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/vpg/core.py#L74-L88) 已核 master 的均值、标准差及按维相加的对数密度。这里固定尺度，在 tanh 前独立抽样，保持循环记忆，不复现其 MLP 和价值更新。控制与 [原推导](ACTOR_LOCAL_RISK_INTERFACE.md) 一致。[Q-Prop](https://arxiv.org/abs/1611.02247) 以 critic 引导策略梯度已有先例，[Tucker 等](https://proceedings.mlr.press/v80/tucker18a.html) 的分析提示动作基线不必然降低方差。此次不引入 critic、预测器或优化器。
- [Tallec 等 v2](https://arxiv.org/abs/1901.09732) 讨论动作时间离散化对学习的影响。近期 [ICLR 2025 连续控制动作重复研究](https://openreview.net/pdf?id=PDgZ3rvqHn) 仅能核到首页检索片段，直开受验证页限制。短动作可能改变轨迹但不足以改变任务终点，长时间持续控制又会混入后续决策。先检验固定一拍，再考虑按原探索自相关衰减的扰动，禁事后挑持续时间。既有动作重复和方差缩减技术不能直接列为创新。
- 此处底盘、初始几何分布、48 束距离与本体目标特征、从重置到第六拍的历史、5 Hz、2 ms、模拟接触、终止和预算沿用本车协议。外部任务不匹配，无同场领先推断。无外部规划、航点、额外教师或部署选择器。
