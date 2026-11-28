# 主来源与反证复查：2026-11-25

已重新查看[PPO作者算法说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)、[作者实现](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py)与[CAPG原文页面](https://proceedings.mlr.press/v80/fujita18a.html)。查看范围是算法说明、实现页面和论文摘要/方法概述，不冒称新通读全文或穷尽近期研究；更完整已做审查见day_20261125/t727_postmortem/PRIMARY_MECHANISM_REVIEW.md。未引入外部代码。

PPO的随机策略surrogate不保证确定性均值成功。项目T728最终T727匹配18条件的38/54采样与3/18均值对照、配对差95%区间[.2963,.7593]为本地直接依据；同图条件恢复、不代表原起点或新地图。CAPG说明边界动作密度的重要性；项目已处理边界原子，T730沿用真实sigma审计，不把它包装成新clipping修复。

安全终止目标会失去密集进度信号；退火可能减少探索。这两项结合可能互补也可能同时失效，作者资料不保证组合有效。旧T718噪声对照未过增益门、T719既有结果加权监督失败、T725六点梯度不支持严重压制均保留。T730不再做行为克隆或权重扫描，也不把这些旧失败换名复跑。

四格比较只能报告固定共同seed/预算下描述性交互。组合不自动产生论文创新；选择门槛引入的条件执行必须明确披露。若当前单因素完整结果已通过practical门槛，则此接力自动停止，不因想填满夜间而训练。
