# T981　动作条件风险差为什么要核对梯度

2026-12-15 检索并核对一手材料。未下载或执行外部训练代码。

- [Liu 等，ICLR 2018](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/04/Action-dependent-Control-Variates-for-Policy-Optimization-via-Stein-Identity.pdf#page=3) 已讨论高斯策略的动作条件控制变量。核对作者代码 [policy.py 第 234–318 行](https://github.com/DartML/PPO-Stein-Control-Variate/blob/f87aab6fc52907cda575ef19d0f4ff8400b233a6/optimization/policy.py#L234-L318) 及 [main_algo.py](https://github.com/DartML/PPO-Stein-Control-Variate/blob/f87aab6fc52907cda575ef19d0f4ff8400b233a6/optimization/main_algo.py#L338-L350)。其中区分拟合价值和降低方差的训练目标，并使用优势归一化。此处用独立配对实测代价差、固定尺度和可解析 tanh 导数。没有复用其 PPO、GAE 或引入额外部署网络。
- [Tucker 等，ICML 2018](https://proceedings.mlr.press/v80/tucker18a.html) 的反例和[作者复核说明](https://github.com/brain-research/mirage-rl/blob/master/README.md)提示应核算真正施加到策略的梯度。两对独立样本的差平方除以二，条件期望是估计量协方差的迹。因此把局部均值梯度映射回 6,146 个参数后比较，不能只看拟合误差。起点固定，每点仅两次估计，估计本身可能很不稳定。
- [Zeng 等，ICML 2026](https://proceedings.mlr.press/v306/zeng26z.html) 摘要讨论组内比较的基线选择。其任务不同，本次不引入收缩调参。上述研究与本车的观测、非全向动力学、障碍时序、5 Hz 决策及 2 ms 接触审核不构成同场比较。控制变量、核回归、梯度纠偏各自都有先例。
- [T980](T980_LOCAL_RESULTS.md) 已确认 96 对中 17 对改变安全结果。也有 41 对峰值代价差为零，强行校正可能引入新噪声。只检验可见历史对风险差和梯度的增量，不能从差值任务推出绝对安全阈值或选择最优分支的可靠性。
