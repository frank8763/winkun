# T847：T786 旧训练起点的确定性名义对照

2026-12-06 查阅 PPO（arXiv v2，第 3 节和第 5 节算法 1）、DAgger（AISTATS 2011，第 2–3 节）、DART（CoRL 2017，第 3–5 节及附录 4.4–4.5）、Montenegro 等（ICML 2024，arXiv v2 第 2 节及定理 5.2）和 Patterson 等（JMLR 2024，第 4.4 节）。同时逐行查看 PPO 和 DART 作者实现的固定提交。仅引用研究设计，未运行或移植外部实现。

## 本地已有证据

T792 用冻结 T786 第四批末 Actor 在训练专用 `dev_task6_20` 上执行四条自主闭环，固定 NumPy 采样噪声，标准差 0.05。T817 接续的是其中种子 2 的含噪档案，原对照在第 13,189 个物理步碰撞。两个单段干预在锁定采样历史及相同分叉积分状态下安全到达，固定顺序的首个成功分支已逐字节复现。档案说明该回合可受局部动作影响；同一 Actor 独自从 reset 用确定性模式续行的终态仍待核定。[T792 采样协议](../../day_20261201/t792/PROTOCOL.md) · [T817 分叉协议](../../day_20261205/t817_direction_control/seed2_training_fork/PROTOCOL.md) · [T817 分叉结果](../../day_20261205/t817_direction_control/seed2_training_fork/RESULTS.md)

T819 锁定同一训练 reset、场景、初始积分状态、观察、目标和上限。T817 U 第二块末及第三块末各自安全到达，分别用 19,027 和 18,692 个物理步。T819 也核对了同起态、同目标的 T666 确定性成功历史。U 与 T666 的成功各自属于其 Actor 谱系。T847 用原 T786 Actor 单次无干预运行补齐这一项。[T819 协议](../t819_training_coverage/PROTOCOL.md) · [T819 结果](../t819_training_coverage/FINDINGS.md)

## 原文和作者实现

- **PPO 的采样与确定性动作是两个执行分支。** 原文算法 1 用旧策略收集轨迹后优化替代目标。OpenAI Baselines 固定提交 `ea25b9e8b234e6ee1bca43083f8f3cf974143998`（MIT）在 PPO1 收集器传入 `stochastic=True`，同一策略头依该开关选择采样或众数。对角高斯实现的众数为均值，采样另加尺度化噪声。这解释了同一权重和初态下 T792 与 T847 的闭环结论为何需要各自记录。T847 的确定性分支以 Stage 原生定义为准。[PPO 原文](https://arxiv.org/pdf/1707.06347v2#page=5) · [收集器](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo1/pposgd_simple.py#L129-L135) · [策略分支](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo1/mlp_policy.py#L48-L54) · [高斯定义](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/common/distributions.py#L227-L248) · [许可证](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/LICENSE)
- **固定同策略的零扰动基准才能定义后续恢复的参照。** DAgger 第 2–3 节解释了动作怎样改变后续访问状态。算法在学习者或混合策略访问的状态上查询专家并聚合数据。DART 第 4 节向监督者实际执行的动作注入噪声，让示范纳入相应的纠偏。固定提交 `c6b2a860f393d274da20c0df8be06154b99070f8` 将原监督者的意图动作与叠加扰动的执行分开，并先以零协方差初始化，随后才在固定迭代替换协方差。Stage 采用基准、执行扰动和续行分别锁定的设计原则。DAgger 的专家标注及混合执行、DART 的专家和协方差训练均未移植。DART 固定树未见独立许可文件。[DAgger 原文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf#page=4) · [DART 原文](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf#page=4) · [初始零协方差](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/framework.py#L32-L49) · [意图与采样动作](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/supervisor.py#L5-L18) · [协方差更新](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/test_dart.py#L53-L66)
- **采样结果无法决定这条确定性轨迹的终局。** Montenegro 等的定理 5.2 分别处理含动作白噪声的期望回报和确定性期望回报，并构造了含噪目标的最优参数切到确定性执行后仍有性能缺口的例子。其上界依赖 Lipschitz 等假设，不能作为 Stage 接触终止的界。DART 第 5 节及附录也记录了不合适的噪声强度可能产生很高的损失，适当设定强度的随机协方差有时能达到其效果。两项结果均不给出 T786 此起点终局或扰动方向的先验判定。[Montenegro 等正式出版页](https://proceedings.mlr.press/v235/montenegro24a.html) · [定理 5.2](https://arxiv.org/pdf/2405.02235v2#page=5) · [DART 补充实验](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf#page=13)

## 对 T847 的判定

本轮仅锁定训练专用 `dev_task6_20` 的 T819 精确 reset，冻结 T786 单 Actor，在原上限内做一次无动作噪声、无转向干预的自主闭环。原生安全到达才取得同谱系名义对照资格，包括核实无接触、无越界、无超时。观测到接触、越界或超时则该固定基准未通过资格。若运行未取得可审计终态，则标记缺测。Patterson 等的配对设计说明共享初态有助于控制比较中的变异，此处沿用配对原则，仅回答这一个训练起点上的资格问题。[T819 起态与终止合同](../t819_training_coverage/PROTOCOL.md) · [Patterson 等第 4.4 节](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf#page=29)

若名义对照合格，后续两家族 ± 转向恢复须另行登记，并从各自名义分叉点匹配分叉前历史、完整积分状态、循环状态和冻结 Actor，锁定干预窗口后用同一 Actor 自主续行。这样才可把终局差异归于预定干预条件。若名义终局失败，未来可能出现的干预成功将回答失败轨迹救回的问题。单条安全到达只确认这条训练名义历史，无法估计恢复率、普遍鲁棒性或独立泛化，也不构成策略晋升依据。[T817 同状态配对先例](../../day_20261205/t817_direction_control/seed2_training_fork/PROTOCOL.md) · [Stage 证据与验收规则](../../research_20261031_navigation/experiment_workflow.md)
