# 固定历史代理与有限步门

2026-12-06 查阅 PPO 2017 v2 §3、原作者 Baselines 公开实现的比率及裁剪损失，以及 TRPO 2015 §6 的局部模型和实测回溯。PPO 使用行为和当前策略的概率比，优势符号决定裁剪行为。Stage 保留既有训练侧行为密度、固定价值估计和聚合尺度，测保存 W′ 的有限变化。此处只有预先固定的单步和接受判据，未引入 TRPO 的 KL 约束、自然梯度或自适应回溯。 [PPO 正文](https://arxiv.org/pdf/1707.06347) · [Baselines PPO2 源码](https://github.com/openai/baselines/blob/master/baselines/ppo2/model.py#L70-L79) · [TRPO §6](https://proceedings.mlr.press/v37/schulman15.pdf)

TaSIL 作者论文 §3–4 在专家满足增量输入到状态稳定性等条件时给出基于导数匹配的闭环界。T853 的标签是两次原生扰动后成功续行的有限响应，未检查这些导数定理假设。Simchowitz 等在连续控制构造中给出闭环误差随时域相对放大的反例，条件包括相应的策略类和示范覆盖。Stage 的原生接触、裁剪、因果循环历史及开发根隔离因此继续按实际记录核验。论文和作者实现仅用于核对，未移植源码。 [TaSIL 全文](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [COLT 2025 反例与正文入口](https://proceedings.mlr.press/v291/simchowitz25a.html) · [Stage 已有作者实现核查](../retention_next/PRIMARY_REVIEW.md)
