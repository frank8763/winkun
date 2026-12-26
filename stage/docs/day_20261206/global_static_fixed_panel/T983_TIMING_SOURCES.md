# 何时采集动作后果

2026-12-15 登记前核对。仅借鉴问题与对照，未使用外部权重或教师。

- [Hoque 等，CoRL](https://proceedings.mlr.press/v164/hoque22a.html) 在有限人工预算下用新颖性和风险分配干预机会。[作者实现](https://github.com/ryanhoque/thriftydagger/blob/master/thrifty/algos/thriftydagger.py#L353-L395) 使用接管分支。这里用训练车自身的距离历史分配成对抽样，不向人请求动作，不在部署和留出测试时计算触发。
- [Karamouzas 等，图 1](https://motion.cs.umn.edu/PowerLaw/KSG-PowerLaw.pdf) 讨论接近关系和单纯距离的差异。斜穿、最近回波换人或遮挡都可能误触发。本车 270° 的离散激光不能直接观测全车净空，触发量只是采样指标，不保证是碰撞时间。预计将接触也可能早已来不及改变结果。
- [Tucker 等](https://proceedings.mlr.press/v80/tucker18a.html) 讨论动作基线与方差。[T981](T981_CONTRAST_RESULTS.md) 局部预测引入更大梯度离差。仅保留[独立高斯配对](ACTOR_LOCAL_RISK_INTERFACE.md)与[原实现](../../../experiments/t817_direction_control/t982_update.py)中的实测项。[T982](T982_LOCAL_RESULTS.md) 起步相对分岔的较大变化也见于只加回报，新增投影相对普通安全组的对应中位数为 0.000113 和 0.000153，不能把总变化归于投影。
- 即使晚一点干预本来就更有效，也可能产生事件采样的假象。按相同分层、相同方向循环错配触发时间，保持时间边际分布。只以动作翻转计数也会奖励破坏原有成功，故另外区分挽回、损伤和独立闭环。没有将采样规则或错配思想本身宣称为首创。
