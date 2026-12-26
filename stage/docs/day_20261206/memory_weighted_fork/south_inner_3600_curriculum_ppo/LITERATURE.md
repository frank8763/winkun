# 固定起态 PPO 小试的文献与实现

2026-12-11 核查 PPO v2 原文 §2.1、§5 和上一小试锁定的 OpenAI PPO2 作者实现；核查 Florensa 等 CoRL 2017 正式论文摘要与 Berkeley 作者项目；另查阅 ICLR 2024 逆向示范课程的公开方法段和 ICLR 2026 OmniReset 的结果段。种子方差依据沿用前轮核过的 Henderson 等正式论文图 5。

- PPO 交替采集当前策略的交互数据并优化裁剪代理。原作者实现按样本计算优势和裁剪损失。Stage 保留自身的终局 MC 加冻结特征 Value、原持有归约及潜变量高斯概率，复原动作只构造起态，PPO 仅用当期自主后缀。 [PPO v2](https://arxiv.org/pdf/1707.06347v2) · [OpenAI PPO2 作者实现](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py#L70-L80)
- Reverse Curriculum 根据学习效果调整初态；ICLR 2024 的示范课程从示范状态重置并配合离线数据，OmniReset 的操作任务对比不同训练起态分布和完整目标分布。Stage 的部分可观测车辆保持实际 120 维因果历史和 48 束、0.2 秒持有、原生终止与匹配控制，只有一个固定训练切点变化，无自动选点、离线模仿或外部实现。较晚起态的收益能否转到较早验收起态，由配对终局决定。 [Reverse Curriculum](https://proceedings.mlr.press/v78/florensa17a.html) · [作者项目](https://bair.berkeley.edu/blog/2017/12/20/reverse-curriculum/) · [ICLR 2024 方法](https://proceedings.iclr.cc/paper_files/paper/2024/file/cd062f8003e38f55dcb93df55b2683d6-Paper-Conference.pdf) · [OmniReset 结果](https://openreview.net/pdf?id=nAO9LcV7nE#page=10)
- Henderson 等图 5 展示随机种子足以改变同一配置的训练结果。Stage 前两次配对 PPO 对北墙的收益也未稳定复验。本块只采用一个配对训练实例，依据逐项闭环原件判断本门，后续收益复验另行登记。 [Henderson 等](https://arxiv.org/pdf/1709.06560#page=5) · [Stage 配对复验](../t786_prefix_ppo_replication_02/FINDINGS.md)
