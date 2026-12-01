# Stage 实际 Adam 位移投影的一手文献核对

2026-12-01。这里的候选是在训练专用旧轨迹上，对当前参数下的循环策略动作输出求参数 Jacobian，再投影 PPO/Adam 已提议的实际参数位移。最接近的先例是 SGP/Adam-GP，其在连续学习 PPO 中已用 Adam 变换后的步做投影。Stage 可检验的区别是保护带自身循环状态的端到端动作输出，以及这种保护能否在独立闭环中保住原有导航能力。

## 方法先例

- **OGD**（Farajtabar 等，AISTATS 2020，§3、算法 1）用旧样本输出坐标对参数的梯度构造保护空间，将新任务梯度投到其正交补。论文以旧任务参数处的 Jacobian 近似训练中的 Jacobian，实证用旧样本子集及真实类别 logit。**GEM**（Lopez-Paz 与 Ranzato，NeurIPS 2017，§3）用旧任务回放损失的梯度形成一阶不增半空间，有冲突才投影，允许旧任务损失改善。两者分别保护输出坐标和约束旧损失方向。 [OGD 原文](https://proceedings.mlr.press/v108/farajtabar20a/farajtabar20a.pdf) · [GEM 原文](https://papers.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf) · [GEM 作者代码](https://github.com/facebookresearch/GradientEpisodicMemory/blob/34c6b8e9a0607db7567301c48b727430d20bee7e/model/gem.py#L180-L213)
- **Adam-NSCL**（Wang 等，CVPR 2021，§4、式 6、算法 1）直接对 Adam 生成的参数更新做投影。保护空间来自旧任务逐层输入特征协方差的近似零空间。作者代码先计算 `update`，再做变换并写入参数。 [Adam-NSCL 原文](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Training_Networks_in_Null_Space_of_Feature_Covariance_for_Continual_CVPR_2021_paper.pdf) · [作者代码](https://github.com/ShipengWang/Adam-NSCL/blob/a2f39b4273aa300739c460b33a5e8d2c674632b2/optim/adam_svd.py#L68-L91)
- **SGP/Adam-GP**（Saha 与 Roy，AAAI 2023，§5、附录 E）已在六个连续 Atari 任务中将 PPO 与 Adam 后投影结合。算法 2 先算一、二阶矩归一化的步，再按旧任务层特征方向的重要性缩放。作者代码的自定义 Adam 路径在写入参数前变换该步，图 9 给出先投影梯度再送入常规 Adam 时出现遗忘的对照。 [SGP 原文及附录](https://arxiv.org/pdf/2302.01386) · [PPO 调用](https://github.com/sahagobinda/SGP/blob/a80e5eac14e5ec90a3ebccc6cf5c4554feb45087/RL_Experiments/rl_module/ppo_sgp.py#L152-L177) · [Adam-GP 作者代码](https://github.com/sahagobinda/SGP/blob/a80e5eac14e5ec90a3ebccc6cf5c4554feb45087/RL_Experiments/rl_module/adam_custom.py#L31-L51)
- **PPO** 用采集当前更新批次的行为策略计算概率比及截断代理目标。OpenAI 的 PPO2 实现用 Adam 更新，可用存储的序列初始 recurrent state 和 reset mask。截断目标不施加硬逐状态 KL 约束，历史回放可用于保持约束，但直接当成当前行为策略批次会改变 PPO 数据假设。Policy Consolidation 也已在连续控制中用历史自身策略正则化当前策略。 [PPO 原文](https://arxiv.org/abs/1707.06347) · [PPO2 作者实现](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py#L70-L141) · [Truly Proximal Policy Optimization](https://proceedings.mlr.press/v115/wang20b/wang20b.pdf) · [Policy Consolidation](https://proceedings.mlr.press/v97/kaplanis19a.html)

## Stage 的证据边界

- 记提议位移为 `d = θ_Adam − θ`，`J` 为在步骤起点 `θ` 对选定旧历史的动作输出求得的 Jacobian。`d_proj = d − J⁺Jd` 是欧氏距离下最接近 `d` 的零空间方向。若按固定数值秩截断，等式只保护保留的行空间方向。对光滑输出，满足 `Jd_proj = 0` 只消去这些固定历史的一阶项。有限步的实际输出差、数值秩与步长保留率需要分别度量。若只约束执行命令，证据只覆盖该命令，随机策略分布及未约束输出需要各自的检查。 [OGD §3](https://proceedings.mlr.press/v108/farajtabar20a/farajtabar20a.pdf) · [Sketched Jacobian Approximations](https://proceedings.mlr.press/v151/heckel22a.html)
- 同一训练历史的观测、上一动作及 reset 条件固定，循环状态从各自参数和该历史重建。若冻结旧 hidden state，则得到条件在该状态下的偏导，遗漏参数经循环状态影响动作的路径。若使用截断前缀，其覆盖止于声明的初始化及窗口。旧历史上的保留只覆盖已选训练样本。整轨迹或起态家族分离能避免相邻时刻跨集合的依赖，闭环仍会由新动作访问不同历史。TaSIL 在明确的动力学稳定性条件下才把专家轨迹上的匹配推至学习策略的轨迹。 [R2D2 §3](https://openreview.net/pdf/387fb2fcee8f74c53cf707a9856f40c458f33933.pdf) · [DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [TaSIL](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7f10c3d66c3b7863a9cda255dcac5bb7-Abstract-Conference.html)
- **Stage 已有反例。** T285 的两种固定稀疏投影在各自选中状态上的最大动作差为 `5.22e−7` 和 `6.80e−7`，保留超过 99.9% 的原位移范数，两者在关键旧五米闭环仍发生接触。结果支持把训练历史的有限步保护与独立原生闭环结果分开报告。若要归因于投影方向，证据需要同父模型、同批次及同 Adam 状态的原更新对照，另用等位移范数对照区分缩短步长的效果。旧端看实际安全到达和接触，新端看新增安全到达。 [Stage T285 实证](../../long_distance_20261101/T285_FINDINGS.md)

OGD 已有输出 Jacobian 正交保护，Adam-NSCL 已有实际 Adam 步投影，SGP 已有 PPO 中的 Adam 后投影。这里的具体组合应写作这些方法在 Stage 循环导航上的应用。可能成立的研究贡献取决于训练专用历史的保护证据、严格未参与构造的闭环验收，以及与资源匹配对照相比同时取得旧能力保持和新能力增益。
