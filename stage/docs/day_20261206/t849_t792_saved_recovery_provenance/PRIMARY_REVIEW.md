# T849 保存策略与闭环终局来源核验的一手依据

2026-12-06。核对范围为公开报告、框架文档、论文指定章节、固定提交的作者实现，以及 T845 与 T792 `fixed_batch_gate` 的归档文档。T849 的证据来自既有 T786 前状态和已保存 W′、D′ 的历史终局。 [T849 协议](PROTOCOL.md)

## 保存的策略、闭环行为和更新轨迹

美国国家科学院等机构在 2019 年报告中将计算可复现性定义为使用同样的输入数据、计算步骤、方法、代码和条件得到一致的计算结果。独立重复研究则由各项研究自行取得数据。验收前应明确比较的计算结果。检查点 SHA256 核对文件身份，记录核对覆盖所列原生终局，训练更新的逐位审计直接比较各步梯度、参数和优化器状态。PyTorch 官方教程也分别记录了供推理使用的模型参数与续训所需的优化器状态。Continual World 作者在同一固定提交中分别提供训练命令和用保存日志再制图表的入口。 [NASEM 报告执行摘要，第 1–2 页](https://www.nationalacademies.org/read/25303/chapter/2) · [PyTorch 检查点教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training) · [Continual World 作者说明，固定提交](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/README.md#L89-L127)

PyTorch 2.15 官方文档说明，种子和确定性算子配置只能限制特定环境中的不确定性。浮点加法不具结合律，相同数学表达式的两种计算顺序可能得到不同末位。T792 原审计中，冻结优势和 16 次 Value 更新逐位匹配，Actor 梯度从第一次反向传播起就出现哈希差异，4 次 Actor 更新及其 Adam 状态的原定逐位审计失败。末次 Actor 参数与 Adam 一阶矩的最大绝对差分别约为 `1.39e-17` 和 `6.07e-17`。本地诊断发现改变已知梯度分量的累加次序能产生同量级差异，原始底层执行路径仍未查明。补审从保存的 W′ 精确重建 D′ 的策略哈希，核对 13 条原记录及 W′ 首次碰撞的逐字节重复。两项审计结果各自有效。 [PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.15/notes/randomness.html#reproducibility) · [PyTorch 数值精度说明](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html#numerical-accuracy) · [T792 Actor 差异原始说明](../../day_20261201/t792/fixed_batch_gate/ACTOR_AUDIT_FINDINGS.md) · [T792 独立补审](../../day_20261201/t792/fixed_batch_gate/INDEPENDENT_RECORD_CHECK.json)

## 按同一重置比较遗忘与恢复

Wołczyk 等在 NeurIPS 2021 的 Continual World §4.1 以单项任务训练段末成功率减去该任务在整个序列末的成功率计算遗忘，再汇总各项差值。固定提交的作者代码按任务计算两个时点各末五条评估记录的均值并相减。正负差值可以在平均时抵消。补充表 14 中，两种 PackNet 设置的末期平均成功率都报告为 0.87，遗忘点估计分别为 +0.01 和 −0.01，区间重叠。仅凭末期平均无法识别失守任务。Stage 借鉴同一任务前后的配对原则，以匹配重置下的原生闭环终局为单位。 [Continual World §4.1，式 1 与式 3](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4) · [作者的逐任务遗忘计算，固定提交](https://github.com/awarelab/continual_world/blob/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa/continualworld/results_processing/tables.py#L96-L142) · [补充材料表 14](https://proceedings.neurips.cc/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Supplemental.pdf#page=18)

T845 核验的同一冻结 T786 在两项旧任务和 sector2、sector5 均安全到达。T792 的四条共享训练回合由该 T786 采集，来自 sector0 与 sector7。W′ 是该批 PPO 加既有旧任务回放后的保存检查点。D′ 是在该 W′ 上施加固定转向响应修正的保存策略，锁定历史中的驱动命令逐位一致。T792 原记录显示，W′ 在旧例 `dev_task6_21` 第 16,180 步碰撞，完整失例重复逐字节相同。W′ 在另一旧例及两个新任务均安全到达，D′ 在同组四例均安全到达。若四个更新前后重置身份与原记录均核对一致，可据此报告该固定开发面板的一项旧成功失守及 D′ 的恢复，同时保留两项既有新能力的到达读数。 [T845 更新前读数](../t845_t786_baseline_provenance/FINDINGS.md) · [T792 原固定批次合同](../../day_20261201/t792/FIXED_BATCH_FORGETTING_GATE.md) · [T792 逐例终局](../../day_20261201/t792/fixed_batch_gate/RESULTS.md) · [原归档读回](../../day_20261201/t792/fixed_batch_gate/EVIDENCE_REMOTE_RECEIPT.json)

这里的效应范围是一个已用开发批次上的保存策略转向修正。普通回放与响应加权的因果比较需要另有两个匹配训练臂，在共同父状态、采样、优化预算和逐例验收下单独改变权重规则。四例均已用于开发验收。未见任务的泛化证据来自开发选择结束后的独立留出闭环。 [T849 协议](PROTOCOL.md) · [CoinRun 论文 §3.2](https://proceedings.mlr.press/v97/cobbe19a/cobbe19a.pdf#page=3)
