# T979　为什么先检验训练中的后侧风险覆盖

2026-12-15 登记前核对。仅使用训练专用仿真，不导入外部代码和数据。

- [Jiang 等，ICML 2021](https://proceedings.mlr.press/v139/jiang21b.html)提出根据训练潜力重放关卡。[作者 LevelSampler 实现](https://github.com/facebookresearch/level-replay/blob/main/level_replay/level_sampler.py#L236-L251)中可结合采样得分和距上次抽取的间隔。核读 main，未锁定版本。本轮不从历史表现筛场景，不重放旧轨迹。只在训练分布为预定八个起点构造一个固定位置变化，以相同的探索噪声检验环境覆盖的作用。不能把困难样本训练本身列为创新。
- [Jiang 等，NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/d3e2d61af1e9612ddecd099144e50404-Abstract-Conference.html)讨论课程诱导的分布偏移。后人位置变化也会改变可见性、提前终止和两侧联合可行性，可能让安全与危险之间的对比消失。为此留出全取原分布，任务回报与剩余代价交叉对照，统计后侧越线、有无越线共存、同起点实际安全到达和前后碰撞，另查车载输入。约束有限，不能推断所有车辆或行人环境中的效果。
- [T978 的证据](T978_POLICY_RESULTS.md)中名义前紧和后紧训练各八个，实测前后侧低于 5 cm 分别在 14 和 2 个起点出现。仅从训练分布提出机制。后侧缺乏风险可能来自训练时前碰撞截尾、初始纵向位置或侧向冲突时机，增加覆盖不保证形成有效安全学习信号。[原代价先例](T978_POLICY_SOURCES.md)和[时间归因](T978_CREDIT_NOTE.md)沿用。原作的感知、关卡、动作接口及步长均不作为本车的参考分数。这里是车载 48 束距离及自身与目标特征的 5 Hz 循环策略，2 ms 仿真，真值仅用于离线代价与复核。没有 PLR、SCPO 或外部论文算法复现，未接入 T977 预测。
