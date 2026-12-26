# 2026-12-10 复验前文献核对

本次读取 PPO v2 摘要和 OpenAI baselines 的 PPO2 runner 源码页面，未声称重新全文审阅。PPO 是交互采样与代理目标多轮优化交替；本块沿用既有 Stage 实现，不新引入作者代码或更换算法。作者 runner 记录观测、动作、值和负对数概率，并处理终止与回报；本项目仍使用固定终局 Monte Carlo 回报，不能声称复现该 runner 的 GAE。机器人、原48束、120维局部输入、100步持有及0.002秒物理步均按本项目，不以论文基准代替本任务验收。

反面依据读取 Henderson 等 Deep Reinforcement Learning that Matters v3 摘要：方法内随机性使单次收益难解释。采用一个事前固定的新训练随机实例，保留匹配正常重置对照；共享任务和测试流，所以第二次通过仍不足以宣称统计显著、跨场景泛化或新算法。已有 T717/T718 失败和本轮南内带失败持续作为项目负例。暂缓风险头、安全约束、奖励改写与更多更新，避免复验时混入新变量。不声称此次查新穷尽近期研究。

- [PPO v2](https://arxiv.org/abs/1707.06347v2)
- [作者 runner，master 页面，仅核对未复制](https://github.com/openai/baselines/blob/master/baselines/ppo2/runner.py)
- [Deep Reinforcement Learning that Matters v3](https://arxiv.org/abs/1709.06560v3)
