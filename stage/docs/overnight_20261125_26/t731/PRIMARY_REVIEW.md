# 一手来源及反证

沿用本夜已实际核查的[PPO作者算法说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)、[作者源码](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py)、[CAPG原文](https://proceedings.mlr.press/v80/fujita18a.html)。查看范围和限制见t729与t730的PRIMARY_REVIEW及day_20261125/t727_postmortem主来源，未新增外部代码或声称新全文通读。

随机训练surrogate不保证确定性均值表现，T728匹配最终T727的38/54采样与3/18均值为直接本地依据。项目已处理裁剪边界原子，不把T731叫CAPG新修复；真实sigma日志/载荷/复算必须一致。无折扣安全目标会丢失密集进度信号，退火可能减少探索，组合也可能更差；不是PPO作者对该导航设置的保证。

本轮相对完整sigma臂仅改变目标，原安全目标臂exposed174缺测，不伪造完整四格比较。旧T718无额外增益、T719监督失败、T725无严重反梯度压制证据都保留。本候选是已有两个机制的固定组合参考，不自动具备方法创新或普遍抗遗忘能力。
