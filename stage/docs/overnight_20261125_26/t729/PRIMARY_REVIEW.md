# 已有主文献与反证

本轮沿用 day_20261125/t727_postmortem/PRIMARY_MECHANISM_REVIEW.md 已完成的一手文献审查，并于准备时重新查看以下主来源。没有新增外部算法代码。

- [PPO 原文](https://arxiv.org/abs/1707.06347)、[作者算法说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)及[作者实现](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py)：随机训练的 surrogate 与确定性均值的安全成功率不是同一验收量。常用优势归一化本身不是错误；退火是机制消融，不是该论文保证有效的治疗方案。
- [Nota 与 Thomas](https://arxiv.org/abs/1906.07073)：折扣目标和更新采样测度须精确陈述。A臂去折扣并使用终止安全目标，但保留 PPO clip、估计 Value、批内优势归一化，不能冒称得到了精确无偏概率梯度。稀疏目标会失去密集进度信号，可能更差，这是重要反证。
- [CAPG 原文](https://proceedings.mlr.press/v80/fujita18a.html)及[作者实现](https://github.com/pfnet-research/capg)：动作裁剪的密度需处理边界原子。项目已有该处理，不把本轮包装成新 clipping 修正；退火必须使用真实 sigma 逐样本核验密度。
- [CLEAR 原文](https://proceedings.neurips.cc/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf)：本轮不是完整 CLEAR/VTrace/value-cloning 重现，也没有证据宣称超越现有论文。

本地反证：T718 旧模型的噪声对照并未通过增益标记；T725 六个点梯度余弦全正且比例≤1.18；T727 加保持项旧改善新下降。T728 当前独立检验最终模型采样/均值差异；本组两个臂预先固定，不按其结果选择来源、点、seed或权重。任何结论限于固定容量、单训练seed、已曝光同图集合。
