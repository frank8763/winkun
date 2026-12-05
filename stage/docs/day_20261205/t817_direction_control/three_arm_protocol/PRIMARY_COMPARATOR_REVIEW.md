# 三臂比较的原始方法依据

## LCPO-P 的原始定义

- Hamadanian 等在 ICLR 2025 论文附录 E.1 式 (18)–(19) 中，将旧样本的平均交叉熵乘以 `κ` 加入 PPO 损失。固定参考分布时，交叉熵等于参考熵加 `D_KL(π_ref || π_candidate)`。作者实现先冻结本批 PPO 更新开始前的策略在旧观察上的类别概率，再用这些软目标做多次 minibatch Adam，第一步的锚定梯度在参考点为零。代码同时使用 PPO 裁剪和熵项，近期样本的均值 KL 可提前停止后续 minibatch，旧样本的均值 KL 用于记录。附录中的硬约束求解属于 LCPO 主算法，LCPO-P 的旧样本约束来自损失中的软惩罚。[论文 E.1](https://arxiv.org/html/2302.02182v3#A5.SS1) · [论文 §4.2](https://arxiv.org/html/2302.02182v3#S4.SS2) · [官方 LCPO-P 更新](https://github.com/pouyahmdn/LCPO/blob/aeb93563cbd6ede13e145381ec3f90e0ac840c41/windy-gym/agent/core_alg/core_lcppo.py#L20-L66) · [Adam 设置](https://github.com/pouyahmdn/LCPO/blob/aeb93563cbd6ede13e145381ec3f90e0ac840c41/windy-gym/agent/a2c.py#L45-L56)
- 原方法从有界 reservoir 抽取历史观察，用当前近期窗口筛选外部上下文的分布外样本。官方 `windy-gym` 实现用环境的差异检测函数，五次抽样尝试仍凑不齐一批则用普通 PPO。旧观察只提供锚定项，PPO 和 Value 的回报、动作、优势来自当前批。[论文附录 C](https://arxiv.org/html/2302.02182v3#A3) · [官方训练入口](https://github.com/pouyahmdn/LCPO/blob/aeb93563cbd6ede13e145381ec3f90e0ac840c41/windy-gym/agent/lcppo.py#L18-L39) · [官方 OOD 缓冲区](https://github.com/pouyahmdn/LCPO/blob/aeb93563cbd6ede13e145381ec3f90e0ac840c41/windy-gym/buffer/buffer_ood.py#L19-L59) · [官方 PPO 与 Value 数据流](https://github.com/pouyahmdn/LCPO/blob/aeb93563cbd6ede13e145381ec3f90e0ac840c41/windy-gym/agent/core_alg/core_lcppo.py#L75-L115)

## Stage 对照的命名与解释

建议名称为 **mean latent Gaussian KL projection (LCPO-P-inspired matched control)**，结果表可简称 **KL projection**。两保护臂共用 Stage 均匀回放 PPO/Adam、固定旧成功历史及原参考策略、Adam 后的求解步骤、PPO 接受下限和参数半径。KL 臂在相同历史条件下使用裁剪前潜变量分布的 `mean D_KL(π_ref || π_candidate)` 硬门，命令臂使用裁剪后实际执行命令的最大偏差硬门。这项比较检验两种锚定指标在同一更新规则下的差异。两者分别取均值与最大值，汇报时应把动作表示和聚合方式一起视为比较因素，同时记录约束触发次数与实际接受的更新幅度。原论文的端到端算法比较还涉及软损失、每批重建参考及上下文筛选。[Stage 两轮固定协议](../new_skill_continual/PROTOCOL.md) · [LCPO-P 论文附录 E.1](https://arxiv.org/html/2302.02182v3#A5.SS1)

## 闭环指标

Continual World §4 式 (3) 以每项任务训练结束时的成功率减去全序列末的成功率衡量遗忘。T817 旧任务在第一轮丢失、第二轮恢复，单看末轮会漏掉该事件。Stage 应逐轮报告配对冻结任务的安全到达和丢失/恢复，再报告末轮保留与首次确定性习得。新任务首次到达与 Continual World 式 (2) 的前向迁移使用不同指标，后者还需要等交互预算的单任务学习曲线作为参照。[Continual World §4](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4) · [Stage 两轮结果](../new_skill_continual/SUMMARY.md)
